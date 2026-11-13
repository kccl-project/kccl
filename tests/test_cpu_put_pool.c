/**
 * test_cpu_put_pool.c
 *
 * CPU-plugin puts between two pthread ranks, below and above the size at
 * which the plugin splits a put over the communicator's host threads, at
 * unaligned sizes and offsets.  Checks that only large puts start host
 * threads, none with KCCL_HOST_THREADS=0 or 1, that kccl_comm_host_run()
 * covers its range exactly once (also for an alignment larger than the range,
 * and in a child forked after the threads started), and that no thread
 * outlives kccl_comm_destroy().
 */

#define _GNU_SOURCE
#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/wait.h>

#include "kccl/kccl.h"

extern kccl_plugin_ops_t* kccl_plugin_register(void);

#define NRANKS   2
#define MAX_SIZE ((16u << 20) + 13)
#define SLACK    128
#define GUARD    0xEE

static pthread_barrier_t g_bar;
static uint8_t* g_src[NRANKS];
static uint8_t* g_dst[NRANKS];
static int g_base_tasks, g_expect_pool;
static int g_failures;

#define FAIL(...) do { fprintf(stderr, "  [FAIL] " __VA_ARGS__); \
    __atomic_add_fetch(&g_failures, 1, __ATOMIC_RELAXED); } while (0)

static int count_tasks(void) {
    DIR* d = opendir("/proc/self/task");
    if (!d) return -1;
    int n = 0;
    struct dirent* e;
    while ((e = readdir(d)))
        if (e->d_name[0] != '.') n++;
    closedir(d);
    return n;
}

/* Every rank puts `size` bytes into its peer's buffer, then checks its own. */
static void put_round(kccl_comm_t comm, int rank, size_t size, size_t doff,
                      size_t soff) {
    const int peer = 1 - rank;
    kccl_buffer_t lb = { .ptr = g_src[rank] + soff, .size = size };
    kccl_buffer_t rb = { .ptr = g_dst[peer] + doff, .size = size };
    kccl_result_t r = kccl_put(comm, peer, &lb, &rb, size, NULL);
    if (r != KCCL_SUCCESS)
        FAIL("rank %d put size=%zu: %s\n", rank, size, kccl_result_str(r));
    pthread_barrier_wait(&g_bar);

    const uint8_t* d = g_dst[rank];
    for (size_t i = 0; i < doff; i++)
        if (d[i] != GUARD) { FAIL("rank %d size=%zu: byte %zu before dst written\n",
                                  rank, size, i); break; }
    if (memcmp(d + doff, g_src[peer] + soff, size) != 0)
        FAIL("rank %d size=%zu doff=%zu soff=%zu: wrong data\n", rank, size, doff, soff);
    for (size_t i = doff + size; i < doff + size + SLACK / 2; i++)
        if (d[i] != GUARD) { FAIL("rank %d size=%zu: byte %zu after dst written\n",
                                  rank, size, i); break; }
    memset(g_dst[rank], GUARD, doff + size + SLACK / 2);
    pthread_barrier_wait(&g_bar);
}

static void put_sizes(kccl_comm_t comm, int rank, const size_t* sizes, size_t n) {
    static const size_t offs[] = { 0, 1, 63 };
    for (size_t s = 0; s < n; s++)
        for (size_t o = 0; o < sizeof(offs) / sizeof(offs[0]); o++)
            put_round(comm, rank, sizes[s], offs[o], (offs[o] * 7 + 5) % 64);
}

typedef struct { uint8_t* hits; size_t align; int misaligned; } cover_t;

static void cover_part(void* arg, size_t lo, size_t hi) {
    cover_t* c = arg;
    if (lo % c->align) __atomic_store_n(&c->misaligned, 1, __ATOMIC_RELAXED);
    for (size_t i = lo; i < hi; i++) c->hits[i]++;
}

static void check_host_run(kccl_comm_t comm) {
    const size_t n = 1000003;
    static const size_t aligns[] = { 0, 1, 64, 4096 };
    uint8_t* hits = malloc(n);
    for (size_t a = 0; a < sizeof(aligns) / sizeof(aligns[0]); a++) {
        memset(hits, 0, n);
        cover_t c = { hits, aligns[a] ? aligns[a] : 1, 0 };
        if (kccl_comm_host_run(comm, cover_part, &c, n, aligns[a]) != KCCL_SUCCESS)
            FAIL("kccl_comm_host_run align=%zu failed\n", aligns[a]);
        for (size_t i = 0; i < n; i++)
            if (hits[i] != 1) { FAIL("align=%zu: element %zu run %d times\n",
                                     aligns[a], i, hits[i]); break; }
        if (c.misaligned) FAIL("align=%zu: part starts off alignment\n", aligns[a]);
    }

    memset(hits, 0, n);
    cover_t big = { hits, SIZE_MAX, 0 };
    if (kccl_comm_host_run(comm, cover_part, &big, 2, SIZE_MAX) != KCCL_SUCCESS ||
        hits[0] != 1 || hits[1] != 1)
        FAIL("align larger than the range skipped elements\n");

    /* The workers stay in the parent; a child must still finish the job. */
    pid_t pid = fork();
    if (pid == 0) {
        alarm(20);
        memset(hits, 0, n);
        cover_t c = { hits, 64, 0 };
        kccl_comm_host_run(comm, cover_part, &c, n, 64);
        for (size_t i = 0; i < n; i++)
            if (hits[i] != 1) _exit(1);
        _exit(kccl_comm_destroy(comm) == KCCL_SUCCESS ? 0 : 1);
    }
    int st = 0;
    if (pid < 0 || waitpid(pid, &st, 0) != pid || !WIFEXITED(st) || WEXITSTATUS(st))
        FAIL("kccl_comm_host_run in a forked child did not finish\n");
    free(hits);
    if (kccl_comm_host_run(NULL, cover_part, NULL, 1, 1) != KCCL_ERR_INVALID_ARGUMENT ||
        kccl_comm_host_run(comm, NULL, NULL, 1, 1) != KCCL_ERR_INVALID_ARGUMENT ||
        kccl_comm_host_run(comm, cover_part, NULL, 0, 1) != KCCL_SUCCESS)
        FAIL("kccl_comm_host_run argument checks\n");
}

static void* rank_main(void* arg) {
    const int rank = (int)(long)arg;
    kccl_config_t cfg = { .device_type = KCCL_DEVICE_CPU,
                          .max_buffer_size = 1u << 20 };
    kccl_comm_t comm;
    if (kccl_comm_create(&comm, NRANKS, rank, kccl_plugin_register(), &cfg)
            != KCCL_SUCCESS) {
        fprintf(stderr, "rank %d: comm create failed\n", rank);
        exit(1);
    }
    pthread_barrier_wait(&g_bar);

    static const size_t small[] = { 1, 63, 4097, (1u << 20) - 1 };
    put_sizes(comm, rank, small, sizeof(small) / sizeof(small[0]));
    if (rank == 0 && count_tasks() != g_base_tasks + NRANKS)
        FAIL("puts below 1 MiB started threads (%d tasks, want %d)\n",
             count_tasks(), g_base_tasks + NRANKS);
    pthread_barrier_wait(&g_bar);

    static const size_t large[] = { 1u << 20, (1u << 20) + 1, (4u << 20) + 7,
                                    MAX_SIZE };
    put_sizes(comm, rank, large, sizeof(large) / sizeof(large[0]));
    if (rank == 0 && (count_tasks() > g_base_tasks + NRANKS) != g_expect_pool)
        FAIL("large puts %s\n", g_expect_pool ? "did not use the host threads"
                                              : "started threads");
    pthread_barrier_wait(&g_bar);

    if (rank == 0) check_host_run(comm);
    pthread_barrier_wait(&g_bar);
    kccl_comm_destroy(comm);
    return NULL;
}

int main(void) {
    /* Parsed as the library does: unset or empty means 4. */
    const char* e = getenv("KCCL_HOST_THREADS");
    cpu_set_t set;
    g_expect_pool = (e && *e ? atoi(e) : 4) > 1 &&
                    (sched_getaffinity(0, sizeof(set), &set) != 0 || CPU_COUNT(&set) > 1);
    if (!g_expect_pool)
        printf("  one host thread: puts run on the calling thread\n");

    kccl_config_t cfg = { .device_type = KCCL_DEVICE_CPU };
    kccl_init(&cfg);
    for (int r = 0; r < NRANKS; r++) {
        g_src[r] = malloc(MAX_SIZE + SLACK);
        g_dst[r] = malloc(MAX_SIZE + SLACK);
        if (!g_src[r] || !g_dst[r]) { fprintf(stderr, "out of memory\n"); return 1; }
        for (size_t i = 0; i < MAX_SIZE + SLACK; i++)
            g_src[r][i] = (uint8_t)(i * 131 + r * 17 + 1);
        memset(g_dst[r], GUARD, MAX_SIZE + SLACK);
    }
    pthread_barrier_init(&g_bar, NULL, NRANKS);
    g_base_tasks = count_tasks();

    pthread_t th[NRANKS];
    for (int r = 0; r < NRANKS; r++)
        pthread_create(&th[r], NULL, rank_main, (void*)(long)r);
    for (int r = 0; r < NRANKS; r++) pthread_join(th[r], NULL);

    /* A joined thread can stay listed for a moment after it exits. */
    int tasks = count_tasks();
    for (int i = 0; i < 200 && tasks != g_base_tasks; i++) {
        usleep(10000);
        tasks = count_tasks();
    }
    if (tasks != g_base_tasks)
        FAIL("%d threads left after kccl_comm_destroy\n", tasks - g_base_tasks);
    kccl_finalize();
    if (count_tasks() != g_base_tasks)
        FAIL("threads left after kccl_finalize\n");

    for (int r = 0; r < NRANKS; r++) { free(g_src[r]); free(g_dst[r]); }
    pthread_barrier_destroy(&g_bar);
    if (g_failures) return 1;
    printf("  CPU put over host threads test PASSED\n");
    return 0;
}
