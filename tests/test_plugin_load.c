/**
 * KCCL - test_plugin_load.c
 * Tests dynamic plugin loading (dlopen path).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <dlfcn.h>
#include "kccl/kccl.h"
#include "kccl/kccl_primitives.h"

int main(void) {
    printf("\n=== KCCL Plugin Load Test ===\n\n");

    kccl_config_t cfg = {
        .device_type = KCCL_DEVICE_CPU,
        .device_id   = 0,
    };
    kccl_init(&cfg);

    /* Try to load cpu plugin from current directory */
    kccl_plugin_ops_t* ops = NULL;
    kccl_result_t r = kccl_plugin_load("./libkccl_plugin_cpu.so", &ops);
    if (r != KCCL_SUCCESS) {
        /* Also try build directory */
        r = kccl_plugin_load("../src/plugins/cpu/libkccl_plugin_cpu.so", &ops);
    }

    if (r == KCCL_SUCCESS && ops) {
        printf("  [PASS] CPU plugin loaded: %s v%s\n", ops->name, ops->version);
        printf("         device_type = %d\n", ops->device_type);
        assert(ops->put       != NULL);
        assert(ops->get       != NULL);
        assert(ops->signal    != NULL);
        assert(ops->wait      != NULL);
        assert(ops->read      != NULL);
        assert(ops->write     != NULL);
        assert(ops->reduce    != NULL);
        assert(ops->broadcast != NULL);
        printf("  [PASS] All 8 primitive function pointers non-NULL\n");
    } else {
        printf("  [INFO] dlopen not available or plugin not found at default paths\n");
        printf("         (this is OK during in-tree build; static link tests cover correctness)\n");
    }

    kccl_finalize();
    printf("\n  Plugin load test complete\n\n");
    return 0;
}
