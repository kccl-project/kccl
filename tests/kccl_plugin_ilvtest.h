/**
 * kccl_plugin_ilvtest.h - test-only plugin for the device-memory path: buffers
 * the host cannot touch (PROT_NONE), interleaved over ILVTEST_CHANNELS a word
 * at a time (ptr_add(a, off) = a + off / CH).  Bad accesses fail the primitive.
 */
#pragma once

#include <stddef.h>
#include "kccl/kccl.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ILVTEST_CHANNELS 8
#define ILVTEST_WORD     64
#define ILVTEST_GRANULE  (ILVTEST_CHANNELS * ILVTEST_WORD)   /* 512 */

/* The plugin's entry point.  Pass this table itself to kccl_comm_create():
 * the framework finds the plugin's extensions through its address. */
kccl_plugin_ops_t* kccl_plugin_register(void);

/* Copy logical bytes [off, off + len) of the device buffer at `dev` from or to
 * the host.  Any off and len; the test's way in and out of the layout. */
kccl_result_t ilvtest_h2d(void* dev, size_t off, const void* host, size_t len);
kccl_result_t ilvtest_d2h(void* host, const void* dev, size_t off, size_t len);

/* Device address of logical byte `off` of the buffer at `dev` (off a multiple
 * of ILVTEST_GRANULE) — what the plugin's ptr_add returns. */
void* ilvtest_ptr(void* dev, size_t off);

/* Make reduce_supported() refuse (dtype, op) from now on; -1, -1 clears it. */
void ilvtest_reject(int dtype, int op);

/* Accesses the plugin refused since the last reset. */
int  ilvtest_errors(void);

/* Calls of each primitive since the last reset. */
typedef struct {
    long put, get, mem_copy, reduce, signal, wait;
    long alloc_device, alloc_host;   /* mem_alloc calls by the flag they carried */
} ilvtest_counts_t;
void ilvtest_get_counts(ilvtest_counts_t* out);
void ilvtest_reset_counts(void);

#ifdef __cplusplus
}
#endif
