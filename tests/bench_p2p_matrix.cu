/**
 * bench_p2p_matrix.cu — Measured per-pair GPU P2P unidirectional/bidirectional bandwidth
 *
 * The evaluation nodes have an asymmetric topology that mixes NVLink cliques
 * {0,1}, {2,3} with SYS (PCIe+SMP) cross paths.  Designing KCCL's topology-aware
 * hierarchical AllReduce first requires knowing how many GB/s each path
 * actually delivers.
 *
 * Measurements:
 *   1. canAccessPeer / NativeAtomicSupported / PerformanceRank matrix
 *   2. Unidirectional P2P bandwidth  (i → j, cudaMemcpyPeerAsync)
 *   3. Bidirectional P2P bandwidth   (i ↔ j concurrently, the ring algorithm's real load pattern)
 *   4. Clique-parallel bandwidth     (0→2 and 1→3 concurrently — determines whether the
 *                                     cross-clique paths share a bottleneck or are independent)
 *
 * Build:
 *   nvcc -O3 -arch=sm_86 -o bench_p2p_matrix bench_p2p_matrix.cu
 * Run:
 *   ./bench_p2p_matrix [size_mb=128] [iters=20]
 */

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CK(x) do {                                                          \
    cudaError_t e = (x);                                                    \
    if (e != cudaSuccess) {                                                 \
        fprintf(stderr, "CUDA %s at %s:%d\n",                               \
                cudaGetErrorString(e), __FILE__, __LINE__);                 \
        exit(1);                                                            \
    }                                                                       \
} while (0)

static int    g_ndev  = 0;
static size_t g_bytes = 0;
static int    g_iters = 20;

static std::vector<void*>       d_buf;    /* per-device buffer */
static std::vector<cudaStream_t> d_str;   /* per-device stream */

/* ── Unidirectional: src → dst ─────────────────────────────────────────── */
static double bw_uni(int src, int dst)
{
    CK(cudaSetDevice(src));
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));

    /* warmup */
    for (int i = 0; i < 3; i++)
        CK(cudaMemcpyPeerAsync(d_buf[dst], dst, d_buf[src], src, g_bytes, d_str[src]));
    CK(cudaStreamSynchronize(d_str[src]));

    CK(cudaEventRecord(t0, d_str[src]));
    for (int i = 0; i < g_iters; i++)
        CK(cudaMemcpyPeerAsync(d_buf[dst], dst, d_buf[src], src, g_bytes, d_str[src]));
    CK(cudaEventRecord(t1, d_str[src]));
    CK(cudaStreamSynchronize(d_str[src]));

    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, t0, t1));
    CK(cudaEventDestroy(t0));
    CK(cudaEventDestroy(t1));
    return (double)g_bytes * g_iters / (ms * 1e-3) / 1e9;
}

/* ── Bidirectional: a ↔ b concurrently (the ring algorithm's real load) ─── */
static double bw_bidir(int a, int b)
{
    cudaEvent_t t0, t1;
    CK(cudaSetDevice(a));
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));

    for (int i = 0; i < 3; i++) {
        CK(cudaSetDevice(a));
        CK(cudaMemcpyPeerAsync(d_buf[b], b, d_buf[a], a, g_bytes, d_str[a]));
        CK(cudaSetDevice(b));
        CK(cudaMemcpyPeerAsync(d_buf[a], a, d_buf[b], b, g_bytes, d_str[b]));
    }
    CK(cudaSetDevice(a)); CK(cudaStreamSynchronize(d_str[a]));
    CK(cudaSetDevice(b)); CK(cudaStreamSynchronize(d_str[b]));

    CK(cudaSetDevice(a));
    CK(cudaEventRecord(t0, d_str[a]));
    for (int i = 0; i < g_iters; i++) {
        CK(cudaSetDevice(a));
        CK(cudaMemcpyPeerAsync(d_buf[b], b, d_buf[a], a, g_bytes, d_str[a]));
        CK(cudaSetDevice(b));
        CK(cudaMemcpyPeerAsync(d_buf[a], a, d_buf[b], b, g_bytes, d_str[b]));
    }
    CK(cudaSetDevice(b)); CK(cudaStreamSynchronize(d_str[b]));
    CK(cudaSetDevice(a));
    CK(cudaEventRecord(t1, d_str[a]));
    CK(cudaStreamSynchronize(d_str[a]));

    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, t0, t1));
    CK(cudaEventDestroy(t0));
    CK(cudaEventDestroy(t1));
    /* Aggregate bandwidth of both directions */
    return 2.0 * (double)g_bytes * g_iters / (ms * 1e-3) / 1e9;
}

/* ── Concurrent transfers: all given (src,dst) pairs at once ──────────── */
static double bw_concurrent(const std::vector<std::pair<int,int>>& pairs)
{
    for (int i = 0; i < 3; i++)
        for (auto& p : pairs) {
            CK(cudaSetDevice(p.first));
            CK(cudaMemcpyPeerAsync(d_buf[p.second], p.second,
                                   d_buf[p.first],  p.first, g_bytes, d_str[p.first]));
        }
    for (auto& p : pairs) { CK(cudaSetDevice(p.first)); CK(cudaStreamSynchronize(d_str[p.first])); }

    cudaEvent_t t0, t1;
    CK(cudaSetDevice(pairs[0].first));
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    CK(cudaEventRecord(t0, d_str[pairs[0].first]));

    for (int i = 0; i < g_iters; i++)
        for (auto& p : pairs) {
            CK(cudaSetDevice(p.first));
            CK(cudaMemcpyPeerAsync(d_buf[p.second], p.second,
                                   d_buf[p.first],  p.first, g_bytes, d_str[p.first]));
        }
    for (auto& p : pairs) { CK(cudaSetDevice(p.first)); CK(cudaStreamSynchronize(d_str[p.first])); }

    CK(cudaSetDevice(pairs[0].first));
    CK(cudaEventRecord(t1, d_str[pairs[0].first]));
    CK(cudaStreamSynchronize(d_str[pairs[0].first]));

    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, t0, t1));
    CK(cudaEventDestroy(t0));
    CK(cudaEventDestroy(t1));
    return (double)g_bytes * g_iters * pairs.size() / (ms * 1e-3) / 1e9;
}

int main(int argc, char** argv)
{
    int size_mb = (argc > 1) ? atoi(argv[1]) : 128;
    g_iters     = (argc > 2) ? atoi(argv[2]) : 20;
    g_bytes     = (size_t)size_mb * 1024 * 1024;

    CK(cudaGetDeviceCount(&g_ndev));
    printf("GPUs=%d  size=%d MB  iters=%d\n\n", g_ndev, size_mb, g_iters);

    /* ── 1. Capability matrix ─────────────────────────────────────────── */
    printf("=== canAccessPeer / NativeAtomic(NVLink) / PerfRank ===\n");
    printf("      ");
    for (int j = 0; j < g_ndev; j++) printf("    GPU%-8d", j);
    printf("\n");
    for (int i = 0; i < g_ndev; i++) {
        printf("GPU%d  ", i);
        for (int j = 0; j < g_ndev; j++) {
            if (i == j) { printf("%-12s", "     -"); continue; }
            int can = 0, atom = 0, rank = -1;
            CK(cudaDeviceCanAccessPeer(&can, i, j));
            cudaDeviceGetP2PAttribute(&atom, cudaDevP2PAttrNativeAtomicSupported, i, j);
            cudaDeviceGetP2PAttribute(&rank, cudaDevP2PAttrPerformanceRank,       i, j);
            printf("  %d/%s/r%-5d", can, atom ? "NVL" : "pci", rank);
        }
        printf("\n");
    }

    /* ── Setup: buffers/streams + enable P2P ──────────────────────────── */
    d_buf.resize(g_ndev);
    d_str.resize(g_ndev);
    for (int i = 0; i < g_ndev; i++) {
        CK(cudaSetDevice(i));
        CK(cudaMalloc(&d_buf[i], g_bytes));
        CK(cudaMemset(d_buf[i], 0, g_bytes));
        CK(cudaStreamCreateWithFlags(&d_str[i], cudaStreamNonBlocking));
        for (int j = 0; j < g_ndev; j++) {
            if (i == j) continue;
            int can = 0;
            CK(cudaDeviceCanAccessPeer(&can, i, j));
            if (can) {
                cudaError_t e = cudaDeviceEnablePeerAccess(j, 0);
                if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
                    fprintf(stderr, "enablePeerAccess %d->%d: %s\n",
                            i, j, cudaGetErrorString(e));
                }
                cudaGetLastError();
            }
        }
    }

    /* ── 2. Unidirectional bandwidth ──────────────────────────────────── */
    printf("\n=== Unidirectional P2P BW (GB/s) — row=src, col=dst ===\n");
    printf("       ");
    for (int j = 0; j < g_ndev; j++) printf("  GPU%-6d", j);
    printf("\n");
    for (int i = 0; i < g_ndev; i++) {
        printf("GPU%d   ", i);
        for (int j = 0; j < g_ndev; j++) {
            if (i == j) { printf("  %-8s", "-"); continue; }
            printf("  %-8.1f", bw_uni(i, j));
        }
        printf("\n");
    }

    /* ── 3. Bidirectional bandwidth ───────────────────────────────────── */
    printf("\n=== Bidirectional P2P BW (GB/s, sum of both directions) ===\n");
    for (int i = 0; i < g_ndev; i++)
        for (int j = i + 1; j < g_ndev; j++)
            printf("  GPU%d <-> GPU%d :  %.1f\n", i, j, bw_bidir(i, j));

    /* ── 4. Concurrent transfer scenarios ─────────────────────────────── */
    if (g_ndev >= 4) {
        printf("\n=== Concurrent transfer scenarios (aggregate GB/s) ===\n");
        printf("  NVLink pairs in parallel   0->1 , 2->3      :  %.1f\n",
               bw_concurrent({{0,1},{2,3}}));
        printf("  Cross-clique in parallel   0->2 , 1->3      :  %.1f\n",
               bw_concurrent({{0,2},{1,3}}));
        printf("  Cross-clique opposite      0->2 , 3->1      :  %.1f\n",
               bw_concurrent({{0,2},{3,1}}));
        printf("  Ring 0->1->2->3->0                          :  %.1f\n",
               bw_concurrent({{0,1},{1,2},{2,3},{3,0}}));
        printf("  Ring 0->1->3->2->0                          :  %.1f\n",
               bw_concurrent({{0,1},{1,3},{3,2},{2,0}}));
    }

    for (int i = 0; i < g_ndev; i++) {
        CK(cudaSetDevice(i));
        cudaFree(d_buf[i]);
        cudaStreamDestroy(d_str[i]);
    }
    printf("\n");
    return 0;
}
