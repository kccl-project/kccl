/**
 * kccl_trace_plugin.c — see kccl_trace_plugin.h.
 *
 * A shared library of its own: the core looks up a plugin's extensions in
 * the library that holds its ops table, so the wrapped table and the wrapped
 * extensions have to live in the same library.
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>

#include "kccl_trace_plugin.h"

#define LOG_MAX 256

static kccl_plugin_ops_t        g_ops;
static const kccl_plugin_ops_t* g_inner;
static kccl_plugin_ext_t        g_ext;
static const kccl_plugin_ext_t* g_inner_ext;

static __thread char t_log[LOG_MAX];
static __thread int  t_len;

static void note(char c) {
    if (t_len < LOG_MAX - 1) t_log[t_len++] = c;
    t_log[t_len] = '\0';
}

static kccl_result_t tr_put(kccl_channel_t ch, int dst, kccl_buffer_t* lb,
                            kccl_buffer_t* rb, size_t size, kccl_stream_t s) {
    note('P');
    return g_inner->put(ch, dst, lb, rb, size, s);
}

static kccl_result_t tr_signal(kccl_channel_t ch, int dst, kccl_semaphore_t sem,
                               kccl_stream_t s) {
    note('S');
    return g_inner->signal(ch, dst, sem, s);
}

static kccl_result_t tr_wait(kccl_channel_t ch, int src, kccl_semaphore_t sem,
                             uint64_t expected, uint64_t timeout_us, kccl_stream_t s) {
    note('W');
    return g_inner->wait(ch, src, sem, expected, timeout_us, s);
}

static kccl_result_t tr_signal_post(kccl_channel_t ch, int dst, kccl_semaphore_t sem,
                                    kccl_stream_t s) {
    note('p');
    return g_inner_ext->signal_post(ch, dst, sem, s);
}

static kccl_result_t tr_flush(kccl_channel_t ch, int dst) {
    note('F');
    return g_inner_ext->flush(ch, dst);
}

static const kccl_plugin_ext_t* find_ext(const kccl_plugin_ops_t* ops) {
    Dl_info info;
    if (!dladdr(ops, &info) || !info.dli_fname) return NULL;
    void* h = dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
    if (!h) return NULL;
    kccl_plugin_ext_fn fn = (kccl_plugin_ext_fn)dlsym(h, KCCL_PLUGIN_EXT_SYMBOL);
    const kccl_plugin_ext_t* ext = fn ? fn() : NULL;
    dlclose(h);
    return ext;
}

kccl_plugin_ops_t* kccl_trace_wrap(kccl_plugin_ops_t* inner) {
    g_inner = inner;
    g_ops = *inner;
    g_ops.put = tr_put;
    g_ops.signal = tr_signal;
    g_ops.wait = tr_wait;
    g_inner_ext = find_ext(inner);
    if (g_inner_ext) {
        g_ext.size = sizeof(g_ext);
        g_ext.signal_post = tr_signal_post;
        g_ext.flush = tr_flush;
    }
    return &g_ops;
}

const kccl_plugin_ext_t* kccl_plugin_ext(void) {
    return g_inner_ext ? &g_ext : NULL;
}

int kccl_trace_has_ext(void) { return g_inner_ext != NULL; }

const char* kccl_trace_log(void) { return t_log; }

void kccl_trace_reset(void) {
    t_len = 0;
    t_log[0] = '\0';
}
