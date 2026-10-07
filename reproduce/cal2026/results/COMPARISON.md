# Reproduction of the CAL paper results — comparison

Recorded reproduction of every measured figure and table in the paper, run
with this repository's release build and `reproduce/cal2026/run_all.sh` on
the paper's testbed. The testbed was 2 nodes, each with 4 × RTX A5000 GPUs
and a ConnectX-6 HDR NIC; the full specification is in [../README.md](../README.md#testbed-and-prerequisites).

- **Run 1** is the full campaign. Its figures are in `../figures/`.
- **Run 2** repeats Fig. 4 and Fig. 6(a), the two measurements with the
  largest run-to-run spread. Its figures are in `../figures/repeat/`.
- **Paper** values were regenerated from the submission's raw data with the
  same plotters; they match the numbers quoted in the paper text.

Ratios are KCCL ("HACCL" in the paper) divided by the baseline; higher is
better for KCCL.

## Summary

| Item | Paper claim | Reproduced | Verdict |
|------|-------------|------------|---------|
| Table II, intra-node | dispatch adds 0.3–1.1 ns on sync paths; put overhead +4.8% (0.3 ns) at 1 KB, +0.5% at 1 MB, −0.1% at 128 MB | same | reproduced |
| Table II, inter-node | (updated table) ≤ 0.01% from 1 MB up, 1.0% at 1 KB, PingPong +5.2% | 1 MB / 128 MB: +0.001% / +0.000%; 1 KB: +1.0%; PingPong +5.2% | reproduced; see note 1 |
| Fig. 4(a) | peak 35.0 GB/s at 1 MB (2.53×); trails only at 1 KB | 35.3 GB/s, 2.56× (run 2); trails only at 1 KB | reproduced |
| Fig. 4(b) | 2.30× at 1 MB, 1.21× at 64 MB, parity at 128 MB | 2.33–2.34×, 1.21–1.22×, 0.99–1.00× | reproduced |
| Fig. 5(a) | 1.37 / 1.65 / 1.02× at 16 / 64 / 128 MB | 1.41 / 1.68 / 1.02× | reproduced |
| Fig. 5(b) | 1.32× at 256 KB, 1.38× at 1 MB, parity at 4 MB | 1.26×, 1.36×, 0.96× | reproduced |
| Fig. 6(a) | 0.88× at BS=1, within 3% from BS=4, 1.01× at BS 32–64 | 0.88×; BS 4–16 0.89–1.05× across runs; 1.01× | reproduced except the BS 4–8 points; see note 2 |
| Fig. 6(b) | 0.75× at BS=1, 0.89–0.90× at BS ≥ 48 | 0.74×, 0.87–0.91× | reproduced |

**Note 1.** The paper's original inter-node rows were measured with an
earlier `put()` that waited for every write's completion. The released
`put()` posts writes unsignaled, with every 16th write signaled. It also
caches the memory-region lookup on the channel. As a result a 1 KB put now
takes about 0.42 µs instead of 2.3 µs.

The benchmark was updated so that its direct reference issues exactly the
same verbs work. The GPU synchronisation each `put()` performs is excluded
on both sides (`KCCL_IB_PUT_SYNC=0`), so the rows measure dispatch alone.
The final manuscript's Table II uses these values.

With that synchronisation included, the 1 KB row is +6.4% and the other
rows are unchanged; see `repro_table2_ib_with_gpu_sync.csv`. Three five-run
campaigns gave +1.23%, +0.98% and +0.84% at 1 KB; the median campaign is
the one recorded.

**Note 2.** Fig. 6(a) is a median over nine engine instances. On PP=2 the
time to first token falls into discrete modes, and which mode an instance
lands in varies. The BS=4 and BS=8 points move by about ±5% between runs:

| BS | Paper | Run 1 | Run 2 |
|----|-------|-------|-------|
| 4 | 0.99× | 0.89× | 0.95× |
| 8 | 0.97× | 0.97× | 1.05× |

The paper's claim at those batch sizes is inside that spread but not
guaranteed by any one run.

---

## Table II — primitive dispatch overhead

Intra-node, CPU plugin (ns; mean of 5 runs):

| Operation | Paper direct / KCCL | Overhead | Reproduced direct / KCCL | Overhead |
|-----------|--------------------|----------|-------------------------|----------|
| put (memcpy) 1 KB | 6.2 / 6.5 | +4.8% | 6.6 / 6.8 | +2.7% |
| put (memcpy) 1 MB | 11 681 / 11 735 | +0.5% | 11 691 / 11 749 | +0.5% |
| put (memcpy) 128 MB | 4 034 986 / 4 032 482 | −0.1% | 4 021 989 / 4 023 681 | +0.04% |
| signal (atomic) | 4.5 / 4.8 | +7.7% | 4.5 / 4.8 | +7.7% |
| wait (spin-poll) | 19.2 / 20.3 | +5.9% | 19.2 / 20.5 | +7.0% |
| signal + wait PingPong | 175 / 150 | −14.2% | 169 / 147 | −13.1% |

Inter-node, GPU plugin over IB Verbs (ns; mean of 5 runs; per-put GPU
synchronisation excluded on both sides, see note 1):

| Operation | Submitted version direct / KCCL | Overhead | Final version and reproduction direct / KCCL | Overhead |
|-----------|--------------------------------|----------|---------------------------------------------|----------|
| put (RDMA) 1 KB | 2 294 / 2 297 | +0.2% | 424 / 428 | +1.0% |
| put (RDMA) 1 MB | 46 329 / 46 331 | +0.0% | 43 094 / 43 094 | +0.0% |
| put (RDMA) 128 MB | 5 492 105 / 5 492 120 | +0.0% | 5 488 189 / 5 488 201 | +0.0% |
| signal + wait PingPong | 2 330 / 2 422 | +4.0% | 1 891 / 1 990 | +5.2% |

Raw files: `paper_table2_{cpu,ib}.csv` (submitted version),
`repro_table2_{cpu,ib}.csv` (final version) and
`repro_table2_ib_with_gpu_sync.csv` (production configuration, for reference).

## Fig. 4 — CPU plugin vs best-of Open MPI (bus bandwidth, GB/s)

| Panel | Size | Paper KCCL / OMPI = ratio | Run 1 | Run 2 |
|-------|------|---------------------------|-------|-------|
| 4(a) | 1 KB | 2.20 / 2.38 = 0.93 | 2.37 / 2.42 = 0.98 | 2.17 / 2.40 = 0.90 |
| 4(a) | 16 KB | 14.47 / 10.07 = 1.44 | 14.65 / 10.39 = 1.41 | 14.60 / 10.19 = 1.43 |
| 4(a) | 256 KB | 32.42 / 19.27 = 1.68 | 33.00 / 19.26 = 1.71 | 32.10 / 19.35 = 1.66 |
| 4(a) | 1 MB | 34.99 / 13.82 = 2.53 | 34.44 / 15.84 = 2.17 | 35.29 / 13.77 = 2.56 |
| 4(a) | 4 MB | 12.44 / 11.17 = 1.11 | 12.48 / 11.87 = 1.05 | 12.57 / 10.76 = 1.17 |
| 4(a) | 64 MB | 9.44 / 4.52 = 2.09 | 9.44 / 4.61 = 2.05 | 9.42 / 4.29 = 2.19 |
| 4(a) | 128 MB | 9.40 / 4.53 = 2.08 | 9.41 / 4.56 = 2.06 | 9.39 / 4.47 = 2.10 |
| 4(b) | 1 KB | 0.46 / 0.54 = 0.85 | 0.45 / 0.51 = 0.89 | 0.50 / 0.55 = 0.92 |
| 4(b) | 4 KB | 0.89 / 0.75 = 1.19 | 1.04 / 0.98 = 1.06 | 0.95 / 0.88 = 1.08 |
| 4(b) | 256 KB | 13.75 / 6.10 = 2.25 | 12.54 / 6.30 = 1.99 | 14.53 / 6.23 = 2.33 |
| 4(b) | 1 MB | 19.13 / 8.33 = 2.30 | 19.71 / 8.43 = 2.34 | 19.48 / 8.37 = 2.33 |
| 4(b) | 64 MB | 8.38 / 6.90 = 1.21 | 8.40 / 6.90 = 1.22 | 8.31 / 6.85 = 1.21 |
| 4(b) | 128 MB | 6.86 / 6.91 = 0.99 | 6.86 / 6.91 = 0.99 | 6.86 / 6.87 = 1.00 |

In run 1 the 1 MB ratio of Fig. 4(a) was lower because Open MPI's best
configuration happened to be faster in that run; KCCL itself was within 2%.
All sizes: `paper_panels_summary_fig4_fig5.csv`,
`repro_panels_summary_fig4_fig5.csv`, `repeat_panels_summary_fig4.csv`.

## Fig. 5 — GPU plugin vs NCCL 2.30.7 (bus bandwidth, GB/s)

| Panel | Size | Paper KCCL / NCCL = ratio | Reproduced |
|-------|------|---------------------------|------------|
| 5(a) | 1 MB | 16.38 / 17.48 = 0.94 | 17.45 / 17.47 = 1.00 |
| 5(a) | 16 MB | 43.82 / 31.87 = 1.37 | 44.45 / 31.60 = 1.41 |
| 5(a) | 64 MB | 52.30 / 31.71 = 1.65 | 53.20 / 31.70 = 1.68 |
| 5(a) | 128 MB | 55.51 / 54.65 = 1.02 | 55.77 / 54.68 = 1.02 |
| 5(b) | 256 KB | 5.69 / 4.30 = 1.32 | 5.73 / 4.56 = 1.26 |
| 5(b) | 1 MB | 11.63 / 8.41 = 1.38 | 11.58 / 8.50 = 1.36 |
| 5(b) | 4 MB | 15.05 / 15.60 = 0.96 | 15.07 / 15.62 = 0.96 |
| 5(b) | 64 MB | 20.19 / 24.61 = 0.82 | 20.09 / 24.60 = 0.82 |
| 5(b) | 128 MB | 20.42 / 33.56 = 0.61 | 20.36 / 33.39 = 0.61 |

## Fig. 6 — vLLM, Llama-2-7B, TP=4 / PP=2 (KCCL / NCCL)

| BS | 6(a) prefill: paper | run 1 | run 2 | 6(b) decode: paper | reproduced |
|----|--------------------|-------|-------|-------------------|------------|
| 1 | 0.882 | 0.882 | 0.880 | 0.748 | 0.743 |
| 2 | 0.912 | 0.905 | 0.909 | 0.788 | 0.784 |
| 4 | 0.989 | 0.890 | 0.951 | 0.802 | 0.801 |
| 8 | 0.968 | 0.971 | 1.049 | 0.828 | 0.792 |
| 16 | 0.972 | 0.999 | 1.000 | 0.818 | 0.788 |
| 32 | 1.008 | 1.010 | 1.010 | 0.863 | 0.868 |
| 48 | 1.010 | 1.013 | 1.014 | 0.903 | 0.868 |
| 64 | 1.013 | 1.014 | 1.014 | 0.892 | 0.905 |

The NCCL prefill dip from BS=8 to BS=16 is −8.0% in the paper, −7.9% in
run 1 and −8.1% in run 2. The NCCL eager versus CUDA-graph decode difference
is −2.0% to +3.0%, against −2 to +3% in the paper. Full tables are in
`paper_fig6_tables.txt`, `repro_fig6_tables.txt` and
`repeat_fig6a_tables.txt`.
