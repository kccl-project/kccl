/**
 * test_mem_api.c
 *
 * kccl_mem_alloc / kccl_mem_free and kccl_mem_register / kccl_mem_deregister
 * through a CPU-plugin communicator of one rank.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kccl/kccl.h"

extern kccl_plugin_ops_t* kccl_plugin_register(void);

#define CHECK(x) do { kccl_result_t _r = (x); if (_r != KCCL_SUCCESS) { \
    fprintf(stderr, "FAIL %s: %s\n", #x, kccl_result_str(_r)); return 1; } } while (0)

int main(void) {
    kccl_config_t cfg = { .device_type = KCCL_DEVICE_CPU, .max_buffer_size = 1u << 20 };
    kccl_init(&cfg);
    kccl_comm_t comm;
    CHECK(kccl_comm_create(&comm, 1, 0, kccl_plugin_register(), &cfg));

    kccl_memory_t h;
    void* p = NULL;
    CHECK(kccl_mem_alloc(&h, &p, 4096, KCCL_MEM_HOST, comm));
    if (!p || *(void**)h != p) { fprintf(stderr, "FAIL alloc pointer\n"); return 1; }
    memset(p, 0xab, 4096);
    CHECK(kccl_mem_free(h));

    char* buf = malloc(8192);
    CHECK(kccl_mem_register(&h, buf, 8192, KCCL_MEM_HOST, comm));
    if (*(void**)h != buf) { fprintf(stderr, "FAIL register pointer\n"); return 1; }
    CHECK(kccl_mem_deregister(h));
    free(buf);

    if (kccl_mem_alloc(&h, &p, 0, KCCL_MEM_HOST, comm) != KCCL_ERR_INVALID_ARGUMENT ||
        kccl_mem_register(&h, NULL, 64, KCCL_MEM_HOST, comm) != KCCL_ERR_INVALID_ARGUMENT ||
        kccl_mem_free(NULL) != KCCL_ERR_INVALID_ARGUMENT ||
        kccl_mem_free(h) != KCCL_ERR_INVALID_ARGUMENT) {
        fprintf(stderr, "FAIL invalid arguments accepted\n");
        return 1;
    }

    kccl_comm_destroy(comm);
    kccl_finalize();
    printf("  kccl_mem API test PASSED\n");
    return 0;
}
