/**
 * bench_link_overlap.cu — can NVLink and cross-clique PCIe run at the same time?
 *
 * This is the premise that level pipelining rests on.  The hierarchical AllReduce runs its levels
 * back to back: L0 moves S over NVLink, then L1 moves S/2 over the cross-clique
 * PCIe hop.  On this box those two take almost exactly the same time
 * (S/52.8 and (S/2)/26.4), so if the two link types can be driven concurrently,
 * chunk-pipelining the levels turns a sum into a max — a clean 2x — and the
 * non-pipelined 39.6 GB/s ceiling that currently caps the intra-node hierarchical
 * AllReduce at 32.5 GB/s moves to about 79.
 *
 * If instead the copy engines or the fabric serialise the two, level pipelining
 * is worth much less and should be reconsidered before it is built.
 *
 * Topology assumed (verify with tests/bench_p2p_matrix.cu):
 *   NVLink cliques {0,1} and {2,3};  everything else PCIe.
 *
 *   NVLink phase : 0->1 and 2->3        (S bytes each)
 *   PCIe   phase : 0->2 and 1->3        (S/2 bytes each)
 *
 * Three measurements:
 *   1. NVLink phase alone
 *   2. PCIe phase alone
 *   3. both phases issued on independent streams, then one sync
 *
 * Overlap works iff (3) is close to max(1,2) rather than (1)+(2).
 *
 * Build: nvcc -O3 -arch=sm_86 -o bench_link_overlap bench_link_overlap.cu
 * Run:   ./bench_link_overlap [MB] [iters]
 */
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <ctime>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){                     \
    fprintf(stderr,"CUDA %s at %s:%d\n",cudaGetErrorString(e),__FILE__,__LINE__); \
    exit(1);} } while(0)

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* one directed copy on its own stream */
struct Link { int src, dst; size_t bytes; cudaStream_t s; void *sp, *dp; };

int main(int argc, char** argv)
{
    size_t mb    = (argc > 1) ? (size_t)atol(argv[1]) : 128;
    int    iters = (argc > 2) ? atoi(argv[2]) : 20;

    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 4) { fprintf(stderr, "need 4 GPUs, found %d\n", ndev); return 1; }

    const size_t S = mb << 20;          /* NVLink phase moves S      */
    const size_t H = S / 2;             /* PCIe   phase moves S/2    */

    /* enable P2P both ways for every pair we touch */
    const int pairs[4][2] = {{0,1},{2,3},{0,2},{1,3}};
    for (int i = 0; i < 4; i++) {
        for (int d = 0; d < 2; d++) {
            int a = pairs[i][d], b = pairs[i][1-d];
            int can = 0;
            CK(cudaDeviceCanAccessPeer(&can, a, b));
            if (!can) { fprintf(stderr, "no P2P %d->%d\n", a, b); return 1; }
            CK(cudaSetDevice(a));
            cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) CK(e);
        }
    }

    /* per-GPU buffers big enough for either role */
    void* buf[4];
    for (int g = 0; g < 4; g++) {
        CK(cudaSetDevice(g));
        CK(cudaMalloc(&buf[g], S));
        CK(cudaMemset(buf[g], 0, S));
    }

    Link nv[2] = { {0,1,S,0,nullptr,nullptr}, {2,3,S,0,nullptr,nullptr} };
    Link pc[2] = { {0,2,H,0,nullptr,nullptr}, {1,3,H,0,nullptr,nullptr} };

    /* Each source GPU gets one stream per role, so the NVLink copy and the PCIe
     * copy leaving the same GPU are free to run concurrently. */
    for (int i = 0; i < 2; i++) {
        CK(cudaSetDevice(nv[i].src));
        CK(cudaStreamCreateWithFlags(&nv[i].s, cudaStreamNonBlocking));
        nv[i].sp = buf[nv[i].src]; nv[i].dp = buf[nv[i].dst];
        CK(cudaSetDevice(pc[i].src));
        CK(cudaStreamCreateWithFlags(&pc[i].s, cudaStreamNonBlocking));
        pc[i].sp = buf[pc[i].src]; pc[i].dp = buf[pc[i].dst];
    }

    auto issue = [](Link& l) {
        CK(cudaSetDevice(l.src));
        CK(cudaMemcpyPeerAsync(l.dp, l.dst, l.sp, l.src, l.bytes, l.s));
    };
    auto wait = [](Link& l) {
        CK(cudaSetDevice(l.src));
        CK(cudaStreamSynchronize(l.s));
    };

    auto run = [&](int do_nv, int do_pc) {
        /* warm up */
        for (int w = 0; w < 3; w++) {
            if (do_nv) { issue(nv[0]); issue(nv[1]); }
            if (do_pc) { issue(pc[0]); issue(pc[1]); }
            if (do_nv) { wait(nv[0]);  wait(nv[1]);  }
            if (do_pc) { wait(pc[0]);  wait(pc[1]);  }
        }
        double t0 = now_s();
        for (int it = 0; it < iters; it++) {
            if (do_nv) { issue(nv[0]); issue(nv[1]); }
            if (do_pc) { issue(pc[0]); issue(pc[1]); }
            if (do_nv) { wait(nv[0]);  wait(nv[1]);  }
            if (do_pc) { wait(pc[0]);  wait(pc[1]);  }
        }
        return (now_s() - t0) / iters * 1e3;   /* ms */
    };

    printf("S = %zu MB   NVLink phase moves 2x%zu MB, PCIe phase 2x%zu MB   iters=%d\n\n",
           mb, S >> 20, H >> 20, iters);

    double t_nv   = run(1, 0);
    double t_pc   = run(0, 1);
    double t_both = run(1, 1);

    double sum = t_nv + t_pc;
    double mx  = (t_nv > t_pc) ? t_nv : t_pc;

    printf("  %-28s %9.3f ms   (%.1f GB/s aggregate)\n", "NVLink phase alone",
           t_nv, 2.0 * S / (t_nv * 1e-3) / 1e9);
    printf("  %-28s %9.3f ms   (%.1f GB/s aggregate)\n", "PCIe phase alone",
           t_pc, 2.0 * H / (t_pc * 1e-3) / 1e9);
    printf("  %-28s %9.3f ms\n", "both, overlapped", t_both);
    printf("\n  sequential would be   %.3f ms   (sum)\n", sum);
    printf("  perfect overlap is    %.3f ms   (max)\n", mx);
    printf("  measured speedup vs sequential: %.2fx   (perfect = %.2fx)\n",
           sum / t_both, sum / mx);
    printf("\n  => pipelining the levels is worth %.2fx on this hardware\n",
           sum / t_both);

    for (int i = 0; i < 2; i++) {
        CK(cudaSetDevice(nv[i].src)); CK(cudaStreamDestroy(nv[i].s));
        CK(cudaSetDevice(pc[i].src)); CK(cudaStreamDestroy(pc[i].s));
    }
    for (int g = 0; g < 4; g++) { CK(cudaSetDevice(g)); CK(cudaFree(buf[g])); }
    return 0;
}
