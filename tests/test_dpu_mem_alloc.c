/**
 * test_dpu_mem_alloc.c
 *
 * kccl_mem_alloc on a K-DPU communicator (CPU fallback): buffers of 64 MiB and
 * more start on a 2 MiB boundary, so the plugin can back them with huge pages;
 * smaller ones stay page-aligned.  Every buffer comes back zeroed and writable.
 * When THP is not "never", the large ones hold transparent huge pages.  With
 * KCCL_DPU_HUGE_PAGES=0 every buffer is only page-aligned.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>

#include "kccl/kccl.h"

extern kccl_plugin_ops_t* kccl_plugin_register(void);

static int huge_pages_on(void) {
    const char* e = getenv("KCCL_DPU_HUGE_PAGES");
    return !(e && *e == '0');
}

static int thp_possible(void) {
    if (prctl(PR_GET_THP_DISABLE, 0, 0, 0, 0) > 0) return 0;
    FILE* f = fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r");
    if (!f) return 0;
    char buf[128] = "";
    if (!fgets(buf, sizeof(buf), f)) buf[0] = 0;
    fclose(f);
    return buf[0] && !strstr(buf, "[never]");
}

/* AnonHugePages of the mapping that holds p, in bytes. */
static size_t anon_huge_bytes(const void* p) {
    FILE* f = fopen("/proc/self/smaps", "r");
    if (!f) return 0;
    char line[256];
    int in = 0;
    size_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        unsigned long lo, hi;
        if (sscanf(line, "%lx-%lx ", &lo, &hi) == 2) {
            if (in) break;
            in = (uintptr_t)p >= lo && (uintptr_t)p < hi;
        } else if (in && sscanf(line, "AnonHugePages: %zu kB", &kb) == 1) {
            break;
        }
    }
    fclose(f);
    return kb * 1024;
}

int main(void) {
    kccl_config_t cfg = { .device_type = KCCL_DEVICE_KDPU, .max_buffer_size = 1u << 20 };
    kccl_comm_t comm;
    if (kccl_comm_create(&comm, 1, 0, kccl_plugin_register(), &cfg) != KCCL_SUCCESS) {
        fprintf(stderr, "comm create failed\n");
        return 1;
    }
    static const struct { size_t size, align; } cases[] = {
        { 4096, 4096 }, { (1u << 20) + 5, 4096 }, { (64u << 20) - 1, 4096 },
        { 64u << 20, 2u << 20 }, { (96u << 20) + 7, 2u << 20 },
    };
    const int huge = huge_pages_on(), thp = huge && thp_possible();
    int fails = 0;
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        kccl_memory_t h;
        void* p = NULL;
        const size_t n = cases[c].size;
        if (kccl_mem_alloc(&h, &p, n, KCCL_MEM_HOST, comm) != KCCL_SUCCESS || !p) {
            fprintf(stderr, "  [FAIL] alloc %zu\n", n);
            fails++;
            continue;
        }
        const unsigned char* b = p;
        const size_t align = huge ? cases[c].align : 4096;
        if ((uintptr_t)p % align) {
            fprintf(stderr, "  [FAIL] %zu bytes at %p, want %zu-byte alignment\n",
                    n, p, align);
            fails++;
        }
        /* Half: the kernel may fall back to 4 KiB pages for some of them
         * when memory is fragmented. */
        if (thp && cases[c].align > 4096 && anon_huge_bytes(p) < n / 2) {
            fprintf(stderr, "  [FAIL] %zu bytes at %p are mostly on 4 KiB pages\n", n, p);
            fails++;
        }
        if (b[0] || b[n / 2] || b[n - 1]) {
            fprintf(stderr, "  [FAIL] %zu bytes not zeroed\n", n);
            fails++;
        }
        memset(p, 0xA5, n);
        kccl_mem_free(h);
    }
    kccl_comm_destroy(comm);
    printf(fails ? "  SOME TESTS FAILED\n" : "  All DPU mem_alloc tests PASSED\n");
    return fails != 0;
}
