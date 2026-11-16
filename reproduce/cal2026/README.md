# Reproducing the CAL paper results

This directory reproduces the measured figures and tables of

> *HACCL: A Plugin-Based Heterogeneous AI Accelerator Collective Communication
> Library*, IEEE Computer Architecture Letters, 2026, early access, doi:10.1109/LCA.2026.3749609.

The paper calls the library HACCL; it is the KCCL library in this repository.
Plots and CSV columns keep the paper's labels ("HACCL (CPU plugin)",
"HACCL (GPU plugin)", `haccl_bus_gbps`).

**Reproduce from the `cal2026` tag.** The recorded run below, which
reproduces the paper's numbers, used the code of the first public release.
That code is tagged `cal2026`. Later commits on `main` change the library;
for example, a CPU-plugin change (#29) adds about 0.4 ns to a 1 KB put.
Check out the tag before building:

```bash
git checkout cal2026
```

The 1 KB rows of Table II time operations of 5-8 ns, so their percentage
can move by tens of percent between runs of the same build. Compare those
rows in nanoseconds.

It contains:

| Path | Contents |
|------|----------|
| `run_all.sh` | Runs every measurement below with the paper's settings, then draws the figures |
| `plot/gen_paper_figs.py` | Draws Fig. 4(a)(b) and Fig. 5(a)(b), writes `paper_panels_summary.csv` |
| `plot/fig_vllm.py` | Draws Fig. 6(a)(b) and prints the prefill / decode ratio tables |
| `figures/` | Figures produced by the reproduction run recorded below |
| `results/` | That run's per-figure summary tables and its comparison against the paper |

The measurement scripts themselves live in [`scripts/`](../../scripts) at the
repository root.

---

## Which script produces which figure

| Paper | What is measured | Measurement script(s) | Binary / harness | Plotter |
|-------|------------------|-----------------------|------------------|---------|
| **Table II** (intra-node rows) | Dispatch cost of `kccl_plugin_ops_t` vs direct calls, CPU plugin | `scripts/bench_primitive_overhead_avg.sh BUILD 5` | `tests/bench_primitive_overhead` | — (CSV) |
| **Table II** (inter-node rows) | Same, GPU plugin over IB Verbs vs raw `libibverbs` | `KCCL_IB_PUT_SYNC=0 scripts/bench_primitive_overhead_ib.sh BUILD 5` | `tests/bench_primitive_overhead_ib` | — (CSV) |
| **Fig. 4(a)** | CPU plugin vs best-of Open MPI, 1 node × 4 ranks | `scripts/bench_fig4_bestof.sh intra` (5 Open MPI configs × 3 reps) + `scripts/fig4_bestof.py` | `examples/allreduce_cpu_shm` | `plot/gen_paper_figs.py` |
| **Fig. 4(b)** | Same, 2 nodes × 4 ranks | `scripts/bench_fig4_bestof.sh inter` (4 configs × 7 reps) + `scripts/fig4_bestof.py` | `examples/allreduce_cpu_shm` | `plot/gen_paper_figs.py` |
| **Fig. 5(a)** | GPU plugin hierarchical AllReduce vs NCCL, 1 node × 4 GPUs | `scripts/bench_nccl_baseline.sh intra`, `scripts/bench_kccl_topo_sweep.sh BUILD 4` | `examples/allreduce_topo_intra`, nccl-tests | `plot/gen_paper_figs.py` |
| **Fig. 5(b)** | Same, 2 nodes × 4 GPUs (NVLink → PCIe → InfiniBand) | `scripts/bench_nccl_baseline.sh inter`, `scripts/bench_kccl_topo_inter_sweep.sh BUILD` (×5) | `examples/allreduce_topo_inter`, nccl-tests | `plot/gen_paper_figs.py` |
| **Fig. 6(a)** | vLLM prefill throughput, Llama-2-7B, TP=4 / PP=2 | `scripts/run_fig6a_instances.sh` (9 engine instances × 7 reps per backend) | `integrations/vllm/examples/bench_prefill_sched.py` | `plot/fig_vllm.py` |
| **Fig. 6(b)** | vLLM decode throughput, same configuration | `scripts/bench_vllm_e2e.sh` (×3, `REPS=9`, BS 1–64); dashed NCCL + CUDA graphs reference: `scripts/bench_vllm_graphmode.sh` | `integrations/vllm/examples/bench_vllm_e2e.py` | `plot/fig_vllm.py` |

Not reproduced here:

- **Fig. 1** (Llama 3 70B decode breakdown) was profiled with NCCL on a separate
  RTX Pro 6000 cluster and does not involve KCCL.
- **Fig. 2, Fig. 3, Table I, Table III, Table IV** are diagrams and tables
  without measurements.

How each plotted value is derived:

| Figure | Statistic |
|--------|-----------|
| Fig. 4(a) | Per size, the Open MPI configuration with the best median is chosen; median of the 3 runs of that configuration. KCCL values come from the same runs |
| Fig. 4(b) | Same with 7 runs; the band is the interquartile range |
| Fig. 5(a) | Newest KCCL sweep vs NCCL 2.30.7 |
| Fig. 5(b) | Median of the 5 newest KCCL sweeps vs NCCL 2.30.7 |
| Fig. 6(a) | Median across 9 engine instances of each instance's fastest of 7 repetitions; band = min–max over instances |
| Fig. 6(b) | Median of the 3 newest sweeps (9 repetitions each) |
| Table II | Mean over 5 runs; each run is the median of order-alternated trials (direct and dispatched sides take turns running first) |

---

## Testbed and prerequisites

The paper's numbers were measured on two identical nodes:

| Component | Specification |
|-----------|---------------|
| CPU / memory | AMD EPYC 9555 (64 cores, 1 socket), 377 GiB DDR5 |
| GPU | 4 × NVIDIA RTX A5000 per node; NVLink pairs {0,1} and {2,3}, PCIe P2P across |
| NIC | ConnectX-6 InfiniBand HDR 200 Gb/s, GPUDirect RDMA |
| Software | Ubuntu 22.04, CUDA 12.9 (driver 550.163.01), MLNX OFED 24.10 |
| MPI | Open MPI 4.1.2 (system) and Open MPI 5.0.6 with UCX 1.17.0 and xpmem |
| NCCL | 2.30.7 (baseline) and 2.21.5 built from source, each with nccl-tests |
| vLLM | 0.8.5 (V1 engine), PyTorch 2.6.0+cu124 |

On a different machine, absolute numbers will differ. The comparisons the
paper makes (ratios against NCCL and Open MPI on the same hardware) are what
should carry over.

Before the first run, on **both** nodes:

1. Build KCCL with every plugin and the tests:
   ```bash
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
         -DKCCL_BUILD_GPU_IB_PLUGIN=ON -DKCCL_BUILD_TESTS=ON
   cmake --build build -j
   ```
2. Install the baselines:
   - nccl-tests linked against NCCL 2.30.7 and NCCL 2.21.5;
   - Open MPI 5 with UCX, and the `xpmem` kernel module (`/dev/xpmem` mode 0666).

   Pass their paths with `NCCL_TESTS_230`, `NCCL230_LIB`, `NCCL_TESTS_221_SRC`,
   `NCCL221_LIB`, `OMPI5` and `UCX` (see the script headers).
3. Load `nvidia-peermem` and set `ulimit -l unlimited`.
4. Set up vLLM 0.8.5, the KCCL backend and the model weights as described in
   [integrations/vllm/README.md](../../integrations/vllm/README.md). Use the
   same venv path on both nodes.

On the head node only:

- Write `hostfile` with 4 slots per node; see `hostfile.example`.
- Make sure password-less SSH from the head node to the second node works.

---

## Running

```bash
export PEER=node1                       # second node, also used as NODE2 for Ray
export KCCL_HOSTFILE=$PWD/hostfile
export VENV=$HOME/venv-vllm HF_HOME=$HOME/.cache/huggingface
export OMPI5=/opt/ompi UCX=/opt/ucx
export KCCL_TCP_IF=192.168.1.0/24       # subnet MPI bootstrap should use (see below)
bash reproduce/cal2026/run_all.sh       # about 5-6 hours in total
```

Two settings that commonly need attention:

- `KCCL_TCP_IF` restricts Open MPI's TCP traffic to one interface or subnet
  (`--mca btl_tcp_if_include`). It is read by `bench_nccl_baseline.sh`,
  `bench_kccl_topo_inter_sweep.sh` and `bench_cpu_shm_sweep.sh`. Set it on
  hosts that also have docker or other virtual interfaces. Otherwise Open
  MPI may pick an interface the other node cannot reach, and the two-node
  runs hang.
- `RAY_PORT` (default 6379) is the port of the Ray cluster that Fig. 6
  starts on the head node. If another Ray cluster already listens on that
  port, for example inside a container, choose a free one, such as
  `RAY_PORT=6390`. The scripts always join their own cluster through
  `RAY_ADDRESS`, never another one on the host.

Before a full run, a shortened pass checks that every stage runs end to
end in about 15 minutes. Its numbers are not meaningful:

```bash
KCCL_CSV_DIR=/tmp/kccl_smoke FIG_DIR=/tmp/kccl_smoke/figures TAB2_RUNS=1 FIG5A_RUNS=1 FIG5B_RUNS=1 KCCL_ITERS=5 KCCL_WARMUP=2 N_SIZES=3 REPS_INTRA=1 REPS_INTER=1 FIG6_SWEEPS=1 FIG6_REPS=1 FIG6_BATCH_SIZES="1 2" REPEATS=1 REPS=1 INSTANCES=1 GRID="1 2" bash reproduce/cal2026/run_all.sh
```

Run a subset, or only redraw:

```bash
STAGES="fig5"        bash reproduce/cal2026/run_all.sh   # ~35 min
STAGES="fig4"        bash reproduce/cal2026/run_all.sh   # ~2.5 h (4(b) alone ~2 h)
STAGES="fig6"        bash reproduce/cal2026/run_all.sh   # ~1.5 h
STAGES="tab2"        bash reproduce/cal2026/run_all.sh   # ~2 min
STAGES="plot"        bash reproduce/cal2026/run_all.sh   # redraw from existing CSVs
```

Outputs:

- CSVs go to `results/` at the repository root (`KCCL_CSV_DIR`).
- Each stage writes a log to `results/stage_logs/`.
- Figures go to `reproduce/cal2026/figures/` (`FIG_DIR`).

The plotters always pick the **newest** CSVs that match each pattern. A
shortened smoke-test run left in the same directory will therefore end up in
the panels. Point `KCCL_CSV_DIR` at a scratch directory for smoke tests.

The plotters can also be run on their own:

```bash
python3 reproduce/cal2026/plot/gen_paper_figs.py --csv-dir results --out-dir /tmp/figs
python3 reproduce/cal2026/plot/fig_vllm.py       --csv-dir results --out-dir /tmp/figs
```

---

## Recorded results

The `figures/` and `results/` directories hold one full reproduction run on
the paper's testbed, made with this repository's release build:

- `figures/` — Fig. 4(a)(b), 5(a)(b), 6(a)(b) from the full run.
- `figures/repeat/` — a second run of Fig. 4 and Fig. 6(a).
- `results/COMPARISON.md` — paper values against both runs, item by item.

Summary:

| Item | Verdict |
|------|---------|
| Table II, intra-node | Reproduced |
| Table II, inter-node | Reproduced (1 KB +1.0%, 1 MB and above ≤ 0.01%, PingPong +5.2%) |
| Fig. 4(a)(b) | Reproduced; single runs move a few points by up to ±10% at 1 MB and 256 KB, a repeat lands on the paper's values |
| Fig. 5(a)(b) | Reproduced |
| Fig. 6(a) | Reproduced except BS=4–8, which move ±5% between runs |
| Fig. 6(b) | Reproduced |

`tests/bench_primitive_overhead_ib.cu` measures the IB plugin's current
`put()`. Writes are posted unsignaled, with every 16th write signaled, and
the direct reference issues exactly the same verbs work.

The Table II inter-node rows exclude the GPU synchronisation that each
`put()` performs, on both sides, so they measure dispatch alone.
`run_all.sh` therefore runs this benchmark with `KCCL_IB_PUT_SYNC=0`. It
then repeats the run with `KCCL_IB_PUT_SYNC=1`, the production
configuration, for reference; in that run the 1 KB row reads about +6%.
