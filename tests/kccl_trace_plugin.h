/**
 * kccl_trace_plugin.h
 *
 * Test helper: wraps a plugin's ops table and its extensions so that a test
 * can see the order in which a collective calls them on its own thread.
 * Each call appends one letter to the calling thread's log:
 *   P put, S signal, p signal_post, W wait, F flush.
 */

#pragma once

#include "kccl/kccl.h"

/* Wrap `inner`.  Call once, before any communicator uses the result. */
kccl_plugin_ops_t* kccl_trace_wrap(kccl_plugin_ops_t* inner);

/* Whether the wrapped plugin has signal_post() and flush(). */
int kccl_trace_has_ext(void);

/* The calling thread's log since its last reset. */
const char* kccl_trace_log(void);
void kccl_trace_reset(void);
