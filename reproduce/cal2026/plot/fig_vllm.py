#!/usr/bin/env python3
"""Draw Fig. 6(a) and 6(b) of the CAL paper: end-to-end vLLM inference,
LLaMA-2-7B, HACCL vs NCCL, and print the ratio tables behind them.

Two panels, one PDF/PNG each, the same frame as Fig. 4 and Fig. 5:

  fig6a_vllm_prefill      (a) prefill throughput, tok/s
  fig6b_vllm_throughput   (b) decode throughput, tok/s

plus fig6a_vllm_tpot (decode latency, ms/token), which is not a paper panel
but carries the per-token decode numbers.

Both panels are tokens/s and higher-is-better, so the two phases read the same
way.  Prefill throughput is batch_size x input_len / TTFT.

Panel (b) plots the harness's output_tok_per_s, which is

    batch_size x output_len / total_s,   total_s = TTFT + (output_len-1) x TPOT

so prefill is inside the denominator (e.g. 1.31 s of a 3.57 s window at
BS=64).  Prefill is where HACCL is at parity, so this lifts the panel's ratio
above the pure decode rate: at BS=48 the panel reads 0.90x where NCCL TPOT /
HACCL TPOT is 0.84x.  Both series are real but they are not the same
measurement; the per-token one (prefill excluded) is bs/TPOT, drawn as
ms/token in fig6a_vllm_tpot.

Prefill and decode are different regimes -- prefill issues 4-64 MiB
all-reduces where HACCL is at parity, decode issues 8-256 KiB ones where it is
not -- so each gets one panel.

Configuration plotted:

  TP=4, PP=2   two nodes, 8 GPUs.  vLLM makes TP the innermost dimension, so
               each TP group of 4 stays inside one node and HACCL only reduces
               intra-node; the cross-node traffic is PP send/recv, which stays
               on NCCL.

This is the widest configuration a 2-node x 4-GPU testbed supports.
bench_vllm_e2e.sh also measures single-node TP=4/PP=1 (and TP=2/PP=1 with
CFG_A_TP=2); add either by putting its ("tp4"|"tp2", label, ...) row in
CONFIGS.

Colour is the backend (matching Fig. 4/5: HACCL blue, baseline orange) and
line style is the configuration.

Both backends run eager, because HACCL's host-side wait is not
stream-capturable and eager is the only mode in which both execute.  That
makes the plotted ratio a statement about the collective alone.  What eager
costs NCCL is measured separately by scripts/bench_vllm_graphmode.sh (labels
'ncclgraph' / 'nccleager') and printed at the end of this script; set
FIG6B_NCCL_MODE to draw it (see main()).

The reference CSVs are labelled 'ncclgraph', with no underscore after 'nccl',
because 'nccl_graph_*' would match the baseline glob below and silently fold
graph-mode runs into Fig. 6's own NCCL median.

BS=1 is plotted.  On the V0 engine a single request could not fill a 2-stage
pipeline and that point was dominated by a scheduling stall; the V1 engine
(vLLM 0.8.5) does not have that stall, so there is nothing to exclude.

CSV inputs under --csv-dir (newest win):
  bench_vllm_tp4pp2_{haccl,nccl}_*.csv      scripts/bench_vllm_e2e.sh
  bench_vllm_tp4pp2_ncclgraph_*.csv         scripts/bench_vllm_graphmode.sh
  fig6a_inst/inst_<be>_i<NN>_<ts>.csv       scripts/run_fig6a_instances.sh
  fig6a_inst/aggregate_*.csv                optional recorded aggregate
"""

import argparse
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "reproduce", "cal2026", "figures")

# Same palette and rcParams as gen_paper_figs.py -- keep them in sync.
C_KCCL = "#0072B2"
C_BASE = "#D55E00"
C_GRID = "#D9D9D9"

# In-figure type size, identical to gen_paper_figs.py, which carries the
# reasoning: panels are authored 3.3 in wide and printed at about half that,
# so a size here lands on the page at about half its value.  Fig. 6 sits
# beside Fig. 4 and Fig. 5; if the two files drift, the three figures appear
# set in different sizes.
FS_TICK = 13
FS_AXIS = 15
FS_LEGEND = 12
LW_DATA = 2.5
LW_GRID = 1.0
MS_DATA = 6.6

matplotlib.rcParams.update({
    "pdf.fonttype": 42,          # embed TrueType, not Type-3 (IEEE requirement)
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "axes.linewidth": 1.2,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "xtick.major.size": 5.0,
    "ytick.major.size": 5.0,
})

# (csv infix, label, linestyle, HACCL marker, NCCL marker, drop BS=1)
CONFIGS = [
    # One configuration only -- see the module docstring for the others.
    # drop_bs1 is False: on the V1 engine BS=1 has no pipeline stall.
    ("tp4pp2", "TP=4, PP=2",  "-",  "o", "s", False),
]


def _resolve_csv_dir(cli_value=None):
    """--csv-dir, else $KCCL_CSV_DIR, else <repo>/results."""
    if cli_value:
        return cli_value
    env = os.environ.get("KCCL_CSV_DIR")
    if env:
        return env
    return os.path.join(REPO_ROOT, "results")


def latest_n(pattern, n):
    """The n newest matches, oldest first.  Empty if none."""
    files = sorted(glob.glob(pattern))
    return files[-n:] if files else []


# How many end-to-end runs to combine.  One is not enough: TTFT is a
# single-shot measure taken right after the engine warms up, and repeating the
# whole sweep moved the prefill ratio at a fixed batch size between 0.75x and
# 1.12x while the decode ratios stayed inside 0.02x.  A parity claim off one
# run would report that scatter as a result.  Median across runs, per batch
# size.
N_RUNS = int(os.environ.get("VLLM_RUNS", "3"))


def median_of_latest(csv_dir, infix, be):
    """(median dataframe, paths used) across the N_RUNS newest sweeps, or None."""
    paths = latest_n(os.path.join(csv_dir, f"bench_vllm_{infix}_{be}_*.csv"),
                     N_RUNS)
    if not paths:
        return None
    joined = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df = (joined.groupby("batch_size", as_index=False).median(
              numeric_only=True).sort_values("batch_size"))
    return df, paths


def load_config(csv_dir, infix):
    """(sizes, per-backend median dataframe, runs used) or None."""
    dfs, used = {}, {}
    for be in ("haccl", "nccl"):
        got = median_of_latest(csv_dir, infix, be)
        if got is None:
            return None
        dfs[be], used[be] = got
    sizes = sorted(set(dfs["haccl"]["batch_size"]) & set(dfs["nccl"]["batch_size"]))
    if not sizes:
        return None
    for be, paths in used.items():
        tag = f"median of {len(paths)}" if len(paths) > 1 else "single run"
        print(f"  {infix:7s} {be:6s} {tag}: "
              f"{', '.join(os.path.basename(p) for p in paths)}")
    return sizes, dfs


# ── Panel (a): prefill throughput from the instance sweep ────────────────────
#
# TTFT at a fixed batch size on PP=2 is multimodal *per engine instance*, and
# which mode holds the majority is a property of the instance rather than of
# the batch size.  A median of a few runs therefore reports a draw: it can put
# a spurious notch into the HACCL curve at BS=8, immediately left of the real
# chunked-prefill dip at BS=16, where the two cannot be told apart.
#
# scripts/run_fig6a_instances.sh samples the instance axis instead: nine fresh
# engines, identical settings and prompts, several repetitions each.  What is
# plotted is the median across instances of each instance's *fastest*
# repetition, with a min-max band across those per-instance bests.  The fastest
# repetition is the mode-stable measure -- every instance reaches the fast
# mode, they differ in how often -- and the band says how repeatable it is.
#
# Nine instances remove the BS=8 notch under every candidate statistic
# (median-of-medians included), so the notch is a few-instance draw and not the
# choice of statistic.  A global best over all instances x repetitions is not
# used: one lucky draw at a single point can erase the chunk-boundary dip,
# which is real.
#
# Absent instance CSVs, panel (a) falls back to a recorded aggregate, and then
# to the median-of-runs path with no band.
FIG6A_INST_SUBDIR = "fig6a_inst"


def _inst_newest(csv_dir):
    """Newest instance-sweep timestamp under csv_dir/fig6a_inst, or None."""
    d = os.path.join(csv_dir, FIG6A_INST_SUBDIR)
    paths = glob.glob(os.path.join(d, "inst_*_i??_*.csv"))
    if not paths:
        return None, []
    # inst_<be>_i<NN>_<date>_<time>.csv
    def ts_of(p):
        parts = os.path.basename(p)[:-4].split("_")
        return "_".join(parts[-2:])
    newest = max(ts_of(p) for p in paths)
    return newest, sorted(p for p in paths if ts_of(p) == newest)


def _prefill_aggregate(csv_dir):
    """Panel (a) from a pre-aggregated sweep: {backend: {bs: (tok/s, lo, hi)}}.

    Used only when no raw instance CSVs are present.  Without it, panel (a)
    would silently fall through to the median-of-runs path -- the few-instance
    draw the instance sweep exists to replace -- under the same file name.

    The aggregate is read from csv_dir/fig6a_inst/aggregate_*.csv (newest
    wins), columns backend,batch_size,tok_s,lo,hi: the median across instances
    of each instance's fastest repetition, with the min-max band across them.

    This is a fallback, not a replacement: raw inst_*.csv on disk always win,
    and they are what makes panel (a) reproducible from measurements.
    """
    import csv as _csv

    paths = sorted(glob.glob(os.path.join(csv_dir, FIG6A_INST_SUBDIR,
                                          "aggregate_*.csv")))
    if not paths:
        return None
    p = paths[-1]
    out = {}
    with open(p, newline="") as f:
        for r in _csv.DictReader(f):
            out.setdefault(r["backend"], {})[int(r["batch_size"])] = (
                float(r["tok_s"]), float(r["lo"]), float(r["hi"]))
    if not all(be in out for be in ("haccl", "nccl")):
        print(f"[warn] {os.path.basename(p)} is missing a backend -- panel (a) "
              "falls back to the median-of-runs path")
        return None
    print(f"  fig6a   no raw instance sweep; using the recorded aggregate "
          f"{os.path.basename(p)}")
    return out


def prefill_instances(csv_dir):
    """{backend: {bs: (tok/s, lo, hi)}}, or None if there is no sweep on disk."""
    import csv as _csv
    import statistics

    ts, paths = _inst_newest(csv_dir)
    if not paths:
        return _prefill_aggregate(csv_dir)

    raw = {}      # be -> bs -> [per-instance best TTFT ms]
    ilen = {}     # bs -> input_len
    for p in paths:
        be = os.path.basename(p).split("_")[1]
        with open(p, newline="") as f:
            for r in _csv.DictReader(f):
                bs = int(r["batch_size"])
                ttfts = [float(v) for v in r["ttft_all_ms"].split(";") if v]
                if not ttfts:
                    continue
                raw.setdefault(be, {}).setdefault(bs, []).append(min(ttfts))
                ilen[bs] = int(r["input_len"])

    if not all(be in raw for be in ("haccl", "nccl")):
        print(f"[warn] instance sweep {ts} is missing a backend -- panel (a) "
              "falls back to the median-of-runs path")
        return None

    out = {}
    for be, per_bs in raw.items():
        for bs, bests in per_bs.items():
            toks = bs * ilen[bs]
            # Lower TTFT is higher throughput, so the band ends swap.
            out.setdefault(be, {})[bs] = (
                toks / (statistics.median(bests) / 1000.0),
                toks / (max(bests) / 1000.0),
                toks / (min(bests) / 1000.0),
            )
    n = {len(v) for per_bs in raw.values() for v in per_bs.values()}
    print(f"  fig6a   instance sweep {ts}: {len(paths)} CSV(s), "
          f"{sorted(n)} instance(s) per point, median of per-instance best")
    return out


def inst_col(d, sizes, idx):
    return np.array([d[b][idx] if b in d else np.nan for b in sizes],
                    dtype=float)


def col(df, sizes, name):
    out = []
    for b in sizes:
        v = df.loc[df["batch_size"] == b, name]
        out.append(float(v.iloc[0]) if len(v) else np.nan)
    return np.array(out)


def panel(ax, all_sizes, series, ylabel, bands=None):
    """series: list of (values, colour, linestyle, marker, label).

    Returns the largest plotted value, which fit_legend() needs.

    bands: optional list of (lo, hi, colour) drawn under the lines, the same
    shading Fig. 4/5 use.  Panel (a) carries one per backend.
    """
    x = np.arange(len(all_sizes))
    for lo, hi, colour in (bands or ()):
        ax.fill_between(x, lo, hi, color=colour, alpha=0.18, lw=0, zorder=1)
    # Legend order is the order of `series`; paint order is zorder.  They are
    # set independently so HACCL reads first in the legend, as on Fig. 4 and
    # Fig. 5, while still drawing over the baseline where the curves overprint.
    for vals, colour, ls, marker, label in series:
        ax.plot(x, vals, color=colour, ls=ls, marker=marker, ms=MS_DATA,
                lw=LW_DATA, label=label,
                zorder=3 if label.startswith("HACCL") else 2)
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in all_sizes], fontsize=FS_TICK)
    ax.set_xlabel("Batch Size", fontsize=FS_AXIS)
    ax.set_ylabel(ylabel, fontsize=FS_AXIS)
    ax.set_xlim(-0.4, len(all_sizes) - 0.6)
    ax.grid(axis="y", color=C_GRID, lw=LW_GRID, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=FS_TICK)
    # One column, always.  At 12 pt "HACCL (GPU plugin)" alone takes most of
    # the axes width, so a second column overflows; bbox_inches="tight" then
    # grows the saved figure and the axes shrink until the batch-size labels
    # collide.
    ax.legend(fontsize=FS_LEGEND, loc="upper left", frameon=False, ncol=1,
              handlelength=2.0, borderaxespad=0.3, labelspacing=0.25,
              columnspacing=1.0)
    finite = np.concatenate([v[np.isfinite(v)] for v, *_ in series]
                            + [np.asarray(h)[np.isfinite(np.asarray(h))]
                               for _, h, _ in (bands or ())])
    top = float(np.max(finite))
    ax.set_ylim(0, top * 1.34)      # provisional; fit_legend replaces it
    return top


def fit_legend(ax, top, clearance=1.10):
    """Raise the y-limit until the legend clears the highest plotted point.

    Same helper as gen_paper_figs.fit_legend, for the same reason: a fixed
    headroom constant is wrong in one direction or the other once the legend
    is set at 12 pt.

    Must run after tight_layout, and the figure has to be drawn once before
    either extent means anything.
    """
    ax.figure.canvas.draw()
    frac = (ax.get_legend().get_window_extent().height
            / ax.get_window_extent().height)
    ax.set_ylim(0, top * min(1.75, 1.0 / max(0.05, 1.0 - frac * clearance)))


def save(fig, out_dirs, stem):
    for d in out_dirs:
        os.makedirs(d, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(d, f"{stem}.{ext}"), dpi=300,
                        bbox_inches="tight")
        print(f"  saved {os.path.join(d, stem)}.pdf / .png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description="Draw Fig. 6(a)(b) of the CAL paper (vLLM end-to-end).")
    ap.add_argument("--csv-dir", default=None,
                    help="directory holding the bench_vllm_* CSVs and the "
                         "fig6a_inst/ subdirectory (default: $KCCL_CSV_DIR, "
                         "else <repo>/results)")
    ap.add_argument("--out-dir", action="append", default=None,
                    help="output directory; may be given more than once "
                         "(default: <repo>/reproduce/cal2026/figures)")
    args = ap.parse_args()

    csv_dir = _resolve_csv_dir(args.csv_dir)
    loaded = []
    for infix, label, ls, mk_h, mk_n, drop_bs1 in CONFIGS:
        got = load_config(csv_dir, infix)
        if got is None:
            print(f"[warn] no CSVs for {infix} -- skipping that configuration")
            continue
        loaded.append((infix, label, ls, mk_h, mk_n, drop_bs1, *got))
    if not loaded:
        sys.exit(f"[ERROR] no Fig. 6 CSVs found under {csv_dir} -- "
                 "run scripts/bench_vllm_e2e.sh")

    all_sizes = sorted({b for e in loaded for b in e[6]})

    tpot_series, thr_series, pre_series = [], [], []
    for infix, label, ls, mk_h, mk_n, drop_bs1, sizes, dfs in loaded:
        # HACCL first: this order is the legend order, and Fig. 4 and Fig. 5
        # both list HACCL above the baseline.  Paint order is set separately
        # by panel() via zorder.
        for be, colour, marker in (("haccl", C_KCCL, mk_h),
                                   ("nccl", C_BASE, mk_n)):
            tp = col(dfs[be], all_sizes, "tpot_ms")
            th = col(dfs[be], all_sizes, "output_tok_per_s")
            # Prefill throughput: every prompt in the batch is prefilled before
            # the first token comes out, so TTFT covers batch_size x input_len
            # tokens.  ttft_ms is milliseconds.
            pre = (np.array(all_sizes, dtype=float)
                   * col(dfs[be], all_sizes, "input_len")
                   / (col(dfs[be], all_sizes, "ttft_ms") / 1000.0))
            if drop_bs1 and 1 in all_sizes:
                # Pipeline stall, not a collective effect -- see module docstring.
                tp[all_sizes.index(1)] = np.nan
                th[all_sizes.index(1)] = np.nan
                pre[all_sizes.index(1)] = np.nan
            # The legend names the backend and, for HACCL, the plugin: these
            # panels use the GPU plugin, the same one Fig. 5 plots, which lets
            # a reader carry Fig. 5's result into Fig. 6.  The configuration is
            # given in the caption.
            name = "HACCL (GPU plugin)" if be == "haccl" else "NCCL"
            tpot_series.append((tp, colour, ls, marker, name))
            thr_series.append((th, colour, ls, marker, name))
            pre_series.append((pre, colour, ls, marker, name))

    # ── panel (a) preferred source: the instance sweep ────────────────────
    inst = prefill_instances(csv_dir)
    pre_bands = []
    if inst:
        sizes_i = sorted(set(inst["haccl"]) & set(inst["nccl"]))
        if sizes_i != all_sizes:
            print(f"[warn] instance sweep grid {sizes_i} != panel grid "
                  f"{all_sizes}; plotting the instance grid for panel (a)")
        pre_series, pre_bands = [], []
        # One configuration in CONFIGS, so its style is unambiguous here.
        _, label, ls, mk_h, mk_n, _ = CONFIGS[0]
        # Two different orders, so they are built in two loops.  The series
        # order is legend order, HACCL first.  The band order is paint order,
        # baseline then HACCL: the bands are translucent fills at one zorder,
        # so where they overlap their order changes the drawing.
        for be, colour, marker in (("haccl", C_KCCL, mk_h),
                                   ("nccl", C_BASE, mk_n)):
            pre_series.append((inst_col(inst[be], sizes_i, 0), colour, ls,
                               marker,
                               "HACCL (GPU plugin)" if be == "haccl"
                               else "NCCL"))
        for be, colour in (("nccl", C_BASE), ("haccl", C_KCCL)):
            pre_bands.append((inst_col(inst[be], sizes_i, 1),
                              inst_col(inst[be], sizes_i, 2), colour))
        pre_sizes = sizes_i

        # Print exactly what panel (a) draws; the median-of-runs table further
        # down is a different measurement.
        print("")
        print("=== Fig. 6(a) as plotted -- prefill throughput (tok/s), "
              "median of per-instance best, band = min..max over instances ===")
        print("  BS  chunks    NCCL  band              HACCL  band"
              "               ratio")
        rs = []
        for b in sizes_i:
            n, nlo, nhi = inst["nccl"][b]
            h, hlo, hhi = inst["haccl"][b]
            rs.append(h / n)
            print(f"  {b:<3d} {-(-b * 512 // 8192):>6d}  {n:7.0f} "
                  f"{nlo:6.0f}..{nhi:<6.0f}  {h:7.0f} {hlo:6.0f}..{hhi:<6.0f}"
                  f"  {h / n:6.3f}x")
        print(f"  -> prefill throughput {min(rs):.3f}x .. {max(rs):.3f}x "
              f"(geomean {float(np.exp(np.mean(np.log(rs)))):.3f}x)")
        # The chunked-prefill boundary: it has to be there on BOTH backends, and
        # by the same factor, or it is not vLLM's scheduler.
        if 8 in inst["nccl"] and 16 in inst["nccl"]:
            for be in ("nccl", "haccl"):
                v8, v16 = inst[be][8][0], inst[be][16][0]
                print(f"  -> {be:5s} BS=8 -> 16 across the 8192-token boundary: "
                      f"{(v16 / v8 - 1) * 100:+.1f}%")
    else:
        print(f"[warn] no {FIG6A_INST_SUBDIR}/inst_*.csv under {csv_dir} -- "
              "panel (a) uses the median-of-runs path "
              "(scripts/run_fig6a_instances.sh)")
        pre_sizes = all_sizes

    # ── panel (b)'s NCCL curve: which execution mode it is drawn in ──
    #
    # "eager" (default) draws one NCCL curve, the eager one, and no graph-mode
    # curve.  "graphs" draws the graph-mode run instead of the eager one.
    # "both" draws eager solid plus graphs as a dashed reference.
    #
    # Graphs move NCCL's TPOT by only a few percent in either direction
    # against its own same-session eager control (and are slower at some batch
    # sizes), so two curves would overprint at panel size.  The measured
    # difference is printed below instead.
    #
    # Eager is the one kept, although graphs is the mode that favours NCCL:
    # HACCL can only run eager, so a graph-mode baseline would change two
    # variables at once -- backend and execution mode -- and the ratio would be
    # part collective and part CUDA graph.  Eager against eager isolates the
    # collective.
    FIG6B_NCCL_MODE = os.environ.get("FIG6B_NCCL_MODE", "eager")

    refs = {}
    for infix, label, ls, mk_h, mk_n, drop_bs1, sizes, dfs in loaded:
        got = median_of_latest(csv_dir, infix, "ncclgraph")
        if got is None:
            print(f"[warn] no bench_vllm_{infix}_ncclgraph_*.csv -- panel (b) "
                  "reference curve omitted (scripts/bench_vllm_graphmode.sh)")
            continue
        gdf, gpaths = got
        refs[infix] = gdf
        tag = f"median of {len(gpaths)}" if len(gpaths) > 1 else "single run"
        print(f"  {infix:7s} {'ncclgr':6s} {tag}: "
              f"{', '.join(os.path.basename(p) for p in gpaths)}")
        th = col(gdf, all_sizes, "output_tok_per_s")
        if drop_bs1 and 1 in all_sizes:
            th[all_sizes.index(1)] = np.nan
        if FIG6B_NCCL_MODE == "eager":
            # refs[infix] is still populated above, so the eager-vs-graph
            # tables at the end of main() still print.  Only the curve is
            # dropped.
            continue
        if FIG6B_NCCL_MODE == "graphs":
            # Replace the eager NCCL series rather than adding to it, keeping
            # its solid style and square marker so panel (b) stays a
            # two-curve comparison.  The mode is named in the legend because
            # it differs from panel (a)'s NCCL.
            thr_series[:] = [s for s in thr_series if s[4] != "NCCL"]
            # Appended, not inserted at 0: HACCL leads the legend on every
            # panel, and the graph-mode curve is still the baseline.
            thr_series.append((th, C_BASE, ls, mk_n, "NCCL (CUDA graphs)"))
        else:
            thr_series.append((th, C_BASE, "--", "^", "NCCL, CUDA graphs"))

    out_dirs = args.out_dir or [DEFAULT_OUT_DIR]

    fig, ax = plt.subplots(figsize=(3.3, 2.35))
    top = panel(ax, pre_sizes, pre_series, "Prefill (tok/s)",
                bands=pre_bands)
    plt.tight_layout(pad=0.3)
    fit_legend(ax, top)
    save(fig, out_dirs, "fig6a_vllm_prefill")

    fig, ax = plt.subplots(figsize=(3.3, 2.35))
    # "Decode (tok/s)", not "Decode (output tok/s)".  The y label is rotated,
    # so its length is a height, and the longer string overruns the 2.35 in
    # frame; some matplotlib versions then save it clipped rather than growing
    # the bbox.  Nothing warns either way, so the label has to fit on its own.
    # Every token counted during decode is an output token, and the label
    # pairs with panel (a)'s "Prefill (tok/s)".  The paper calls this series
    # decode throughput; keep the label consistent with that name.
    top = panel(ax, all_sizes, thr_series, "Decode (tok/s)")
    plt.tight_layout(pad=0.3)
    fit_legend(ax, top)
    save(fig, out_dirs, "fig6b_vllm_throughput")

    # Not a paper panel (see the module docstring), but it carries the
    # per-token decode latency numbers.
    fig, ax = plt.subplots(figsize=(3.3, 2.35))
    top = panel(ax, all_sizes, tpot_series, "Decode (ms/token)")
    plt.tight_layout(pad=0.3)
    fit_legend(ax, top)
    save(fig, out_dirs, "fig6a_vllm_tpot")

    # ── ratio tables ─────────────────────────────────────────────────────
    for infix, label, ls, mk_h, mk_n, drop_bs1, sizes, dfs in loaded:
        print("")
        print(f"=== {label} ===")
        n_t, h_t = col(dfs["nccl"], sizes, "tpot_ms"), col(dfs["haccl"], sizes, "tpot_ms")
        n_f, h_f = col(dfs["nccl"], sizes, "ttft_ms"), col(dfs["haccl"], sizes, "ttft_ms")
        n_r, h_r = (col(dfs["nccl"], sizes, "output_tok_per_s"),
                    col(dfs["haccl"], sizes, "output_tok_per_s"))
        ilen = col(dfs["nccl"], sizes, "input_len")
        toks = np.array(sizes, dtype=float) * ilen
        n_p, h_p = toks / (n_f / 1000.0), toks / (h_f / 1000.0)
        # Message size of one TP all-reduce during that prefill: hidden 4096,
        # fp16.  It is what decides which schedule HACCL picks, so print it.
        msg = toks * 4096 * 2
        print("  BS  prefill tok  AR size   prefill tok/s N/H       ratio | "
              "decode tok/s N/H        ratio")
        for i, b in enumerate(sizes):
            flag = "  <- pipeline stall, excluded" if (drop_bs1 and b == 1) else ""
            m = msg[i]
            ms = f"{m/2**20:.0f}M" if m >= 2**20 else f"{m/2**10:.0f}K"
            print(f"  {b:<3d} {toks[i]:9.0f}  {ms:>7s}   "
                  f"{n_p[i]:9.0f} /{h_p[i]:9.0f}  {h_p[i]/n_p[i]:6.3f}x | "
                  f"{n_r[i]:8.1f} /{h_r[i]:8.1f}  {h_r[i]/n_r[i]:6.3f}x{flag}")
        keep = [i for i, b in enumerate(sizes) if not (drop_bs1 and b == 1)]
        r, rp = (h_t / n_t)[keep], (h_p / n_p)[keep]
        rd = (h_r / n_r)[keep]
        print(f"  -> prefill throughput {rp.min():.3f}x .. {rp.max():.3f}x "
              f"(geomean {float(np.exp(np.mean(np.log(rp)))):.3f}x)")
        print(f"  -> decode  throughput {rd.min():.3f}x .. {rd.max():.3f}x")
        print(f"  -> TPOT {r.min():.3f}x .. {r.max():.3f}x "
              f"(decode {(r.min()-1)*100:+.1f}% .. {(r.max()-1)*100:+.1f}%)")

        # ── the same ratios against vLLM's default mode ──────────────────
        # Every number below is derived from the graph-mode measurement rather
        # than by adding a percentage to the eager ratios above: the graph gain
        # is not constant across batch size, so scaling the eager ratios would
        # be an estimate presented as a measurement.
        gdf = refs.get(infix)
        if gdf is None:
            continue
        g_t = col(gdf, sizes, "tpot_ms")
        g_f = col(gdf, sizes, "ttft_ms")
        g_r = col(gdf, sizes, "output_tok_per_s")
        g_p = toks / (g_f / 1000.0)
        print("  --- NCCL eager vs NCCL CUDA graphs (what the eager "
              "requirement costs the baseline) ---")
        print("  BS   TPOT ms  HACCL / NCCLeager / NCCLgraph    "
              "eager/graph  H/eager  H/graph")
        for i, b in enumerate(sizes):
            print(f"  {b:<3d} {h_t[i]:9.3f} /{n_t[i]:9.3f} /{g_t[i]:9.3f}    "
                  f"{n_t[i]/g_t[i]:9.3f}x {h_t[i]/n_t[i]:7.3f}x {h_t[i]/g_t[i]:7.3f}x")
        print("  BS   decode tok/s eager/graph      prefill tok/s eager/graph")
        for i, b in enumerate(sizes):
            print(f"  {b:<3d} {n_r[i]:8.1f} /{g_r[i]:8.1f}  {g_r[i]/n_r[i]:5.3f}x   "
                  f"{n_p[i]:9.0f} /{g_p[i]:9.0f}  {g_p[i]/n_p[i]:5.3f}x")
        gt, gr, gp = (n_t / g_t)[keep], (g_r / n_r)[keep], (g_p / n_p)[keep]
        print(f"  -> graphs give NCCL TPOT {(gt.min()-1)*100:+.1f}% .. "
              f"{(gt.max()-1)*100:+.1f}%, decode tput {(gr.min()-1)*100:+.1f}% .. "
              f"{(gr.max()-1)*100:+.1f}%, prefill tput {(gp.min()-1)*100:+.1f}% .. "
              f"{(gp.max()-1)*100:+.1f}%")
        rp2, rd2, r2 = (h_p / g_p)[keep], (h_r / g_r)[keep], (h_t / g_t)[keep]
        print("  --- HACCL vs NCCL in vLLM's DEFAULT mode ---")
        print(f"  -> prefill throughput {rp2.min():.3f}x .. {rp2.max():.3f}x "
              f"(geomean {float(np.exp(np.mean(np.log(rp2)))):.3f}x)")
        print(f"  -> decode  throughput {rd2.min():.3f}x .. {rd2.max():.3f}x")
        print(f"  -> TPOT {r2.min():.3f}x .. {r2.max():.3f}x "
              f"(decode {(r2.min()-1)*100:+.1f}% .. {(r2.max()-1)*100:+.1f}%)")


if __name__ == "__main__":
    main()
