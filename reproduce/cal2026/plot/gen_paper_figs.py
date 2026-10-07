#!/usr/bin/env python3
"""Draw Fig. 4(a), 4(b), 5(a) and 5(b) of the CAL paper from the sweep CSVs.

Four panels, all bus bandwidth (GB/s) against message size:

  fig4a  CPU plugin (POSIX shm)      vs OpenMPI   intra-node, N=4
  fig4b  CPU plugin + inter-node MPI vs OpenMPI   inter-node, N=8
  fig5a  GPU plugin (hierarchical)   vs NCCL      intra-node, N=4
  fig5b  GPU plugin (hierarchical)   vs NCCL      inter-node, N=8

Inputs (newest files matching each glob under --csv-dir):

  fig4a  bench_cpu_shm_intra_N4_*.csv           scripts/bench_fig4_bestof.sh intra
  fig4b  bench_cpu_shm_inter_bestof_N8_*.csv    scripts/bench_fig4_bestof.sh inter
  fig5a  bench_kccl_topo_N4_*.csv               scripts/bench_kccl_topo_sweep.sh
         bench_nccl_*_intra_230_*.csv           scripts/bench_nccl_baseline.sh intra
  fig5b  bench_kccl_topo_inter_N8_*.csv         scripts/bench_kccl_topo_inter_sweep.sh
         bench_nccl_*_inter_230_*.csv           scripts/bench_nccl_baseline.sh inter

Each panel draws the transport ceiling as a recessive dotted reference line, so
a reader can see how much of the link each library actually gets.

Colours are the Okabe-Ito colourblind-safe pair (blue #0072B2 / vermillion
#D55E00); identity is also carried by line style and marker shape, so the
panels survive greyscale printing.  A legend is always present.

Alongside the figures it writes one consolidated CSV (paper_panels_summary.csv)
holding every plotted point -- panel, message size, HACCL, baseline, ratio --
plus the source CSVs each panel came from, so every number quoted from a panel
can be traced to the sweep that produced it.

Usage:
    python3 gen_paper_figs.py [--csv-dir DIR] [--out-dir DIR]
                              [--summary NAME] [--no-summary] [--panel-h IN]

Outputs fig4a/fig4b/fig5a/fig5b as PDF and PNG.  Re-running after a fresh
sweep is enough; the newest inputs are picked up automatically.
"""

import argparse
import csv
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
DEFAULT_CSV_DIR = os.environ.get("KCCL_CSV_DIR") or os.path.join(REPO_ROOT, "results")
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "reproduce", "cal2026", "figures")

# Okabe-Ito: validated colourblind-safe.  Blue vs vermillion is the
# best-separated pair in that set under all three common CVD types.
C_KCCL = "#0072B2"
C_BASE = "#D55E00"
C_REF = "#8A8A8A"        # ceiling reference -- recessive, never a data series
C_GRID = "#D9D9D9"

# How many sweeps Fig. 4(b) aggregates (= REPS_INTER of bench_fig4_bestof.sh).
# The inter-node path moves between runs by more than some of the differences
# the panel shows, so one sweep cannot carry it; the median of seven can.
FIG4B_RUNS = 7

# Same for Fig. 4(a) (= REPS_INTRA).  With ranks pinned to cores, three sweeps
# agree closely enough for a median; unpinned sweeps are placement noise and
# must not be mixed in.
FIG4A_RUNS = 3

# Same for Fig. 5(b).  This is the only GPU panel whose transport leaves the
# node, and it needs the most sweeps.
#
# Two failure modes occur.  A whole sweep can land wrong at every size, and --
# more often -- a sweep can lose only its small-message end while the large end
# stays exact (e.g. 1 KB latency 698 us against 61 us, yet 16/64/128 MB within
# 0.5 %).  Those small-message points are pure host round trips, so what moves
# them is CPU-side interference from elsewhere on a shared node, and the
# bandwidth-bound end is immune to it.
#
# Five sweeps outvote two such runs; three would not.  No band: the healthy
# sweeps agree to ~1.5 % at the sizes this panel is about.
FIG5B_RUNS = 5

# Fig. 4(b)'s inter-node transport tag.  All configurations ride the same
# ConnectX-6 HDR link and differ only in the software stack above it.
#
#   "tcp"    kernel TCP/IP over IPoIB.  ~0.66 GB/s at 64 MB on a 200 Gb/s
#            fabric -- that measures the transport choice, not the library.
#   "openib" IB verbs through a BTL that Open MPI 4.1 deprecates and 5.0
#            removes.  Measured, but not on its own.
#   "bestof" what the panel reports.  Several configurations (Open MPI 4 openib,
#            Open MPI 5 + UCX variants) are swept and each size takes the pair
#            from whichever gave *OpenMPI* its fastest result, because no single
#            configuration is strongest everywhere.
#
# Loading openib is not free even where it is never used: with it present the
# intra-node panel read 14.1 GB/s at 1 MB, and without it 39.8 -- the same code
# and ranks, on a run that never leaves the node.  bench_fig4_bestof.sh
# therefore includes an openib-free Open MPI 4 configuration as well.
FIG4B_BTL = "bestof"

# ── In-figure type size ──────────────────────────────────────────────────
# Every panel is authored 3.3 in wide and placed at about 0.48 of an IEEE
# column (~1.68 in): a 0.51x reduction.  A size set here therefore lands on the
# page at roughly *half* its value, and these are chosen so the printed result
# clears IEEE's 6 pt floor:
#
#     tick labels 13 -> ~6.6 pt    axis titles 15 -> ~7.6 pt
#     legend      12 -> ~6.1 pt
#
# They live here as one block, not inline in panel(), because changing the
# frame size requires changing these with it.  Strokes scale with the type or
# they read as hairlines beside it.
FS_TICK = 13
FS_AXIS = 15
FS_LEGEND = 12

# ---- Panel frame ------------------------------------------------------
# PANEL_W is fixed: the FS_ sizes above are chosen against the 3.3 in ->
# 0.48-column reduction, so narrowing the frame puts the legend under the 6 pt
# floor.  Height carries no such constraint, because LaTeX scales the file to a
# fixed width.
#
# What height does cost is data area, and not proportionally.  The rotated
# tick labels, the x label and the tick marks take a fixed ~50 pt off the
# bottom whatever the frame height is, so the axes box shrinks faster than the
# frame.  fit_legend() then opens ylim further to clear a legend that has
# become a larger fraction of a smaller box, and it is capped at 1.75 -- past
# that cap the legend overlaps the curves.  Measured usable range: 2.35 (nominal)
# down to 2.10; at 1.95 the OpenMPI legend row sits on the ceiling line of
# Fig. 4(b).  Override with --panel-h to test a value.
#
# Folding the legend to one row does not help: ncol=2 overflows the axes
# width, bbox_inches="tight" then widens the saved file, and scaling it to the
# same column width shrinks every glyph below the floor.
PANEL_W = 3.3
PANEL_H = 2.35
LW_DATA = 2.7
LW_REF = 1.8                  # ceiling line
LW_GRID = 1.0
MS_KCCL = 7.0
MS_BASE = 6.6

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

_TS_RE = re.compile(r"(?<!\d)(\d{8}_\d{6})(?!\d)")


def _age_key(path):
    """Sort key: the <YYYYmmdd>_<HHMMSS> timestamp in the file name, then the
    name itself.

    Sorting by timestamp rather than by plain file name matters where one glob
    matches files from two naming schemes (bench_nccl_baseline_* and the older
    bench_nccl_phase0_*): a plain name sort would rank by prefix, not by age.
    Within one naming scheme the two orders are identical.
    """
    base = os.path.basename(path)
    m = _TS_RE.search(base)
    return (m.group(1) if m else "", base)


def _matches(csv_dir, pattern, exclude):
    return sorted((f for f in glob.glob(os.path.join(csv_dir, pattern))
                   if not any(x in os.path.basename(f) for x in exclude)),
                  key=_age_key)


def latest(csv_dir, pattern, exclude=()):
    """Newest match, ignoring any name containing one of `exclude`.

    The exclusion exists because a sweep script may write variant runs beside
    the default one -- bench_kccl_topo_sweep.sh tags the non-default schedules
    (`..._ring_<ts>.csv`) and those are comparisons, not the panel.  Without the
    filter the panel silently follows whichever variant happened to run last.
    """
    files = _matches(csv_dir, pattern, exclude)
    return files[-1] if files else None


def latest_n(csv_dir, pattern, n, exclude=()):
    """The n newest matches, oldest first.  Empty list if none.

    Used where one sweep cannot carry a panel on its own -- Fig. 4(b), whose
    inter-node path moves between runs by more than the difference the panel is
    supposed to show, and Fig. 5(b), which shares its fabric with the rest of
    the cluster.  Plotting the median of several sweeps states that uncertainty
    instead of hiding it behind whichever sweep ran last.

    `exclude` drops filename variants the same way latest() does, so a panel
    that has comparison runs sitting beside its own (e.g. the schedule-forced-off
    `_pfx0` sweeps) does not silently average them in.
    """
    files = _matches(csv_dir, pattern, exclude)
    return files[-n:] if files else []


def size_label(nbytes):
    b = int(nbytes)
    if b >= 1 << 20:
        return f"{b >> 20}MB"
    if b >= 1 << 10:
        return f"{b >> 10}KB"
    return f"{b}B"


def load(path, bw_col, size_col="size_bytes"):
    """Return {size_bytes: bus_gbps}, dropping rows that did not pass.

    Stdlib csv rather than pandas on purpose: this script needs only
    matplotlib and numpy, so it runs on nodes without pandas.
    """
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if (row.get("pass") or "PASS").strip().upper() != "PASS":
                continue
            v = (row.get(bw_col) or "").strip()
            if not v:
                continue
            try:
                out[int(row[size_col])] = float(v)
            except (KeyError, TypeError, ValueError):
                continue
    return out


def panel(ax, sizes, kccl, base, kccl_label, base_label, ceiling, ceiling_label,
          kccl_band=None, base_band=None, show_band=True):
    """Draw one panel and return the highest value the y-axis has to clear.

    Only the two data series reach the legend; at 12 pt every extra legend row
    costs a large share of a ~104 pt axes.  So:

      ceiling  labelled inline, under its own line.  A reference line that
               names itself needs no legend row, and the label sits next to
               the thing it names.
      band     explained in the figure caption.  It applies to one panel of
               four, so a legend row on every panel is the wrong place for it.
    """
    x = np.arange(len(sizes))
    ky = [kccl.get(s, np.nan) for s in sizes]
    by = [base.get(s, np.nan) for s in sizes]

    if ceiling is not None:
        ax.axhline(ceiling, color=C_REF, ls=":", lw=LW_REF, zorder=1)

    # Bands first, so the median lines draw on top of them.
    for band, colour in ((base_band, C_BASE), (kccl_band, C_KCCL)):
        if not band or not show_band:
            continue
        lo = [band.get(s, (np.nan, np.nan))[0] for s in sizes]
        hi = [band.get(s, (np.nan, np.nan))[1] for s in sizes]
        ax.fill_between(x, lo, hi, color=colour, alpha=0.18, lw=0, zorder=1)

    ax.plot(x, ky, color=C_KCCL, ls="-", marker="o", ms=MS_KCCL, lw=LW_DATA,
            label=kccl_label, zorder=3)
    ax.plot(x, by, color=C_BASE, ls="--", marker="s", ms=MS_BASE, lw=LW_DATA,
            label=base_label, zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels([size_label(s) for s in sizes], fontsize=FS_TICK,
                       rotation=45, ha="right")
    ax.set_xlabel("Message Size", fontsize=FS_AXIS)
    # "Bus BW", not "Bus Bandwidth".  The y label is rotated, so its length is
    # a height, and at 15 pt the full phrase is taller than the 2.35 in frame.
    # Nothing clips -- bbox_inches="tight" grows the saved file instead, which
    # after scaling to a fixed width costs column height for nothing.
    ax.set_ylabel("Bus BW (GB/s)", fontsize=FS_AXIS)
    ax.set_xlim(-0.4, len(sizes) - 0.6)
    ax.grid(axis="y", color=C_GRID, lw=LW_GRID, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=FS_TICK)

    ax.legend(fontsize=FS_LEGEND, loc="upper left", frameon=False,
              handlelength=2.2, borderaxespad=0.3, labelspacing=0.3)

    if ceiling is not None:
        # Under the line, at the left edge.  Under, because the legend sits
        # above it and on Fig. 4(b) the ceiling lands within a legend row of
        # the top.  At the left, because that is where every panel is quietest:
        # the small-message end is round-trip bound, so all curves start near
        # zero there.  Above the line and at the right would collide on
        # Fig. 5(b), where NCCL switches to Tree at 128 MB and finishes above
        # the 25 GB/s line.
        #
        # Every ceiling_label carries a newline for the same reason: set on one
        # line at 12 pt the labels run 55-65 % of the axes width and reach the
        # sizes where the curves have climbed.  Folded, each stays inside the
        # left ~40 %.
        #
        # The white stroke is for Fig. 4(a), where HACCL crosses its own
        # reference line (rising through 33 GB/s towards its 1 MB peak), so a
        # curve runs under the label wherever it is placed.  A filled bbox would
        # grey out both curves over the steepest stretch of the panel; a stroke
        # follows the glyphs and costs a hairline of curve per letter.
        ax.text(-0.3, ceiling * 0.97, ceiling_label, color=C_REF,
                fontsize=FS_LEGEND, ha="left", va="top", linespacing=0.95,
                zorder=4,
                path_effects=[matplotlib.patheffects.withStroke(
                    linewidth=2.6, foreground="white")])

    # Headroom above whichever is higher, the ceiling line or the data -- NCCL
    # switches to Tree at 128 MB and overshoots the single-link ceiling, and a
    # clipped series reads as a missing one.  Provisional: fit_legend() runs
    # after tight_layout and replaces it.
    top = np.nanmax(([ceiling] if ceiling is not None else [])
                    + [v for v in ky + by if np.isfinite(v)])
    ax.set_ylim(0, top * 1.30)
    return top


def fit_legend(ax, top, clearance=1.10):
    """Raise the y-limit until the legend clears the highest plotted point.

    A fixed headroom constant either overlaps the curves on panels with a tall
    legend or wastes part of the frame on the others.  Measuring the legend as
    rendered and clearing it by `clearance` keeps each panel as tight as its
    own legend allows, and keeps the four panels' data areas comparable.

    Must run *after* tight_layout: the axes box moves, and the legend's height
    as a fraction of it -- which is what the arithmetic below needs -- moves
    with it.  Both extents are in display units, so the figure has to be drawn
    once before either is meaningful.
    """
    ax.figure.canvas.draw()
    frac = (ax.get_legend().get_window_extent().height
            / ax.get_window_extent().height)
    # Capped at 1.75.  Without it a legend that grew past half the axes would
    # divide by something near zero and squeeze the data into a strip along
    # the bottom; with the cap that case shows up as an overlapping legend
    # instead of a flat panel.
    ax.set_ylim(0, top * min(1.75, 1.0 / max(0.05, 1.0 - frac * clearance)))


def save(fig, out_dir, stem):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(out_dir, f"{stem}.{ext}")
        fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {stem}.pdf / .png")


def reduce_runs(paths, col, how="median"):
    """Combine several CSVs per size, plus the 25-75th percentile envelope.

    how="median" -- repeats of *the same* configuration.  Median, not mean,
    because a single outlying sweep is exactly what this guards against.

    The band is the interquartile range, not min-max.  With min-max one sweep
    out of seven defines the whole envelope: on Fig. 4(b) at 1 MB the seven
    KCCL values were 19.27 10.01 19.69 16.64 19.80 19.13 18.92 -- six in
    16.6-19.8 and one that alone drew the floor.  What moves such a sweep is the
    node, not the library: HACCL and OpenMPI dip together in the same repeat,
    so the per-sweep *ratio* stays within 2.03-2.49x at 1 MB.  Min-max would
    draw node noise as uncertainty about the claim; quartiles show the same
    runs without letting one of them speak for all.

    how="max" -- *different* baselines, where the honest number to compare
    against is the best one available at each size.  No panel uses it now
    (each names one NCCL release); it is kept because the faster of two
    disagreeing baselines is the rule that cannot be gamed.
    """
    per_run = [load(p, col) for p in paths]
    sizes = set(per_run[0])
    for r in per_run[1:]:
        sizes &= set(r)
    out, band = {}, {}
    for s in sizes:
        vs = sorted(r[s] for r in per_run)
        if how == "max":
            out[s] = vs[-1]
        else:
            out[s] = vs[len(vs) // 2] if len(vs) % 2 else 0.5 * (vs[len(vs) // 2 - 1]
                                                                 + vs[len(vs) // 2])
        if len(vs) > 1:
            # np.percentile's linear interpolation, so the band is the ordinary
            # quartile pair rather than a hand-rolled order statistic.  With
            # n<=4 it degenerates towards min-max, which is correct: there are
            # not enough runs for a quartile to mean anything different.
            band[s] = (float(np.percentile(vs, 25)), float(np.percentile(vs, 75)))
    return out, (band or None), len(per_run)


def build(name, kccl_src, base_src, kccl_label, base_label,
          ceiling, ceiling_label, out_dir, base_reduce="median",
          show_band=True):
    kccl_paths, kccl_col = kccl_src
    base_paths, base_col = base_src
    if isinstance(kccl_paths, str) or kccl_paths is None:
        kccl_paths = [kccl_paths] if kccl_paths else []
    if isinstance(base_paths, str) or base_paths is None:
        base_paths = [base_paths] if base_paths else []
    base_paths = [p for p in base_paths if p]
    if not kccl_paths or not base_paths:
        print(f"[skip] {name}: CSV not found")
        return None

    kccl, kband, nk = reduce_runs(kccl_paths, kccl_col)
    base, bband, nb = reduce_runs(base_paths, base_col, how=base_reduce)
    sizes = sorted(set(kccl) & set(base))
    if not sizes:
        print(f"[skip] {name}: no overlapping sizes between the two CSVs")
        return None

    print(f"[{name}]")
    print(f"  kccl : {', '.join(os.path.basename(p) for p in kccl_paths)}"
          + (f"   (median of {nk})" if nk > 1 else ""))
    print(f"  base : {', '.join(os.path.basename(p) for p in base_paths)}"
          + (f"   ({'faster' if base_reduce == 'max' else 'median'} of {nb})"
             if nb > 1 else ""))

    fig, ax = plt.subplots(figsize=(PANEL_W, PANEL_H))
    top = panel(ax, sizes, kccl, base, kccl_label, base_label, ceiling,
                ceiling_label, kccl_band=kband, base_band=bband,
                show_band=show_band)
    fig.tight_layout(pad=0.3)
    fit_legend(ax, top)
    save(fig, out_dir, name)

    rows = [(s, size_label(s), kccl[s], base[s],
             kccl[s] / base[s] if base[s] else float("nan"))
            for s in sizes]
    src = lambda ps: " + ".join(os.path.basename(p) for p in ps)
    return rows, src(kccl_paths), src(base_paths)


# Human-readable panel titles for the summary CSV.  Keyed by the figure stem so
# the two never drift apart.
PANEL_DESC = {
    "fig4a": "CPU plugin vs OpenMPI, intra-node POSIX shm, N=4",
    "fig4b": "CPU plugin vs OpenMPI, inter-node IB HDR verbs (best-of), N=8",
    "fig5a": "GPU plugin vs NCCL, intra-node NVLink+PCIe, N=4",
    "fig5b": "GPU plugin vs NCCL, inter-node GPUDirect RDMA over IB HDR, N=8",
}


def write_summary(path, tables):
    """One row per plotted point, across all four panels.

    Ratio is HACCL / baseline, so >1 means HACCL is faster.  The two source
    filenames travel with every row rather than sitting in a header comment --
    a CSV with a comment header is a CSV that half the tools mis-parse.
    """
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["panel", "panel_desc", "size_bytes", "size_label",
                    "haccl_bus_gbps", "baseline_bus_gbps", "ratio",
                    "haccl_label", "baseline_label",
                    "haccl_csv", "baseline_csv"])
        for name, (kl, bl, rows, ksrc, bsrc) in tables.items():
            for nbytes, lbl, k, b, r in rows:
                w.writerow([name, PANEL_DESC.get(name, ""), nbytes, lbl,
                            f"{k:.4f}", f"{b:.4f}", f"{r:.4f}",
                            kl, bl, ksrc, bsrc])
    print(f"  saved {os.path.basename(path)}")


def main():
    # Declared before any use of PANEL_H in this function (the --panel-h help
    # string reads it), as Python requires.
    global PANEL_H
    ap = argparse.ArgumentParser(
        description="Draw Fig. 4(a)(b) and 5(a)(b) of the CAL paper.")
    ap.add_argument("--csv-dir", default=DEFAULT_CSV_DIR,
                    help="directory holding the sweep CSVs "
                         "(default: $KCCL_CSV_DIR, else <repo>/results)")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                    help="where the figures and the summary CSV are written "
                         "(default: <repo>/reproduce/cal2026/figures)")
    ap.add_argument("--summary", default="paper_panels_summary.csv",
                    help="consolidated per-point CSV, written under --out-dir")
    ap.add_argument("--no-summary", action="store_true")
    ap.add_argument("--panel-h", type=float, default=None,
                    help=f"panel frame height in inches (default {PANEL_H}); "
                         "width is fixed, see the PANEL_W note")
    a = ap.parse_args()
    csv_dir, out_dir = a.csv_dir, a.out_dir
    if a.panel_h is not None:
        PANEL_H = a.panel_h
        print(f"[panel] frame height overridden: {PANEL_H} in")

    if not glob.glob(os.path.join(csv_dir, "*.csv")):
        sys.exit(f"[ERROR] no CSVs under {csv_dir}")

    specs = [
        # Fig. 4(a) -- CPU plugin vs OpenMPI, one node, 4 ranks.
        # Ceiling: sustained single-stream host memcpy out of DRAM, 33 GB/s.
        # It is a DRAM-resident reference, not a hard bound: a cache-resident
        # working set can exceed it, which is why the label says DRAM -- a
        # point above the line is not an error.  HACCL does exceed it around
        # 1 MB, where the per-rank chunk still fits in cache, and falls below
        # it at 4 MB, where it no longer does.
        #
        # Median of the newest FIG4A_RUNS sweeps, for the same reason as
        # Fig. 4(b): the OpenMPI baseline moves between sweeps by more than
        # some of the differences this panel reports.
        #
        # No band drawn here, unlike Fig. 4(b).  With ranks pinned the sweeps
        # agree to within 1.07x at every size and 1.01x above 4 MB, so the band
        # would be a hairline under the median line.  reduce_runs still
        # computes the envelope; this only stops drawing it.
        dict(name="fig4a",
             kccl_src=(latest_n(csv_dir, "bench_cpu_shm_intra_N4_*.csv",
                                FIG4A_RUNS), "kccl_bus_gbps"),
             base_src=(latest_n(csv_dir, "bench_cpu_shm_intra_N4_*.csv",
                                FIG4A_RUNS), "mpi_bus_gbps"),
             kccl_label="HACCL (CPU plugin)", base_label="OpenMPI",
             show_band=False,
             ceiling=33.0, ceiling_label="DRAM memcpy\n(33 GB/s)"),
        # Fig. 4(b) -- same, two nodes, over IB verbs (see FIG4B_BTL).  On
        # native verbs the panel reaches ~5-8 GB/s, so the 25 GB/s ceiling is
        # roughly 3x the data and shows how much of the fabric each library
        # actually gets.
        #
        # Median of FIG4B_RUNS sweeps with an interquartile band (see
        # reduce_runs for why not min-max).  The band stays on this panel: its
        # transport is shared with everything else on the fabric, and a reader
        # should see the spread rather than take one sweep's word for it.
        # Launch gaps matter for these sweeps: with too short a gap between
        # mpirun launches the openib QP/MR teardown overlaps the next job's
        # start-up and the spread grows by an order of magnitude, which is a
        # property of the harness, not of the transport.
        #
        # `_slice` excluded: bench_cpu_shm_sweep.sh tags its KCCL_CPU_SLICE
        # control runs that way, and they are not the panel.
        dict(name="fig4b",
             kccl_src=(latest_n(csv_dir,
                                f"bench_cpu_shm_inter_{FIG4B_BTL}_N8_*.csv",
                                FIG4B_RUNS, exclude=("_slice",)),
                       "kccl_bus_gbps"),
             base_src=(latest_n(csv_dir,
                                f"bench_cpu_shm_inter_{FIG4B_BTL}_N8_*.csv",
                                FIG4B_RUNS, exclude=("_slice",)),
                       "mpi_bus_gbps"),
             kccl_label="HACCL (CPU plugin)", base_label="OpenMPI",
             ceiling=25.0, ceiling_label="IB HDR peak\n(25 GB/s)"),
        # Fig. 5(a) -- GPU plugin vs NCCL, one node, 4 GPUs.
        # Ceiling: the NVLink NV4 peak of the GPU pairs.  The node has two
        # NVLink cliques joined by PCIe, so a flat ring is bounded by the
        # cross-clique hop.
        #
        # Baseline: NCCL 2.30.7, one release for both GPU panels.  It is the
        # current release and the stricter baseline where NCCL is strongest
        # (inter-node at 128 MB).  The legend says "NCCL"; the release is named
        # in the evaluation configuration.
        #
        # Intra-node, 2.21.5 is faster on this hardware than 2.30.7, because
        # 2.30.7's tuner picks Ring on two NVLink cliques where Tree wins.
        # bench_nccl_baseline.sh measures both releases so that comparison can
        # be reported next to this panel.
        #
        # The NCCL glob accepts both naming schemes of the baseline script
        # (bench_nccl_baseline_* and the older bench_nccl_phase0_*).
        dict(name="fig5a",
             kccl_src=(latest(csv_dir, "bench_kccl_topo_N4_*.csv",
                              exclude=("_ring_", "_2shot_")), "bus_gbps"),
             base_src=(latest(csv_dir, "bench_nccl_*_intra_230_*.csv"),
                       "bus_gbps"),
             kccl_label="HACCL (GPU plugin)",
             base_label="NCCL",
             ceiling=56.25, ceiling_label="NVLink NV4 peak\n(56 GB/s)"),
        # Fig. 5(b) -- GPU plugin vs NCCL, two nodes, 8 GPUs, GPUDirect RDMA.
        #
        # Median of the newest FIG5B_RUNS sweeps rather than whichever ran last;
        # the reason, and why five and not three, is with FIG5B_RUNS above.
        #
        # `_pfx` stays excluded: those files are schedule-forced-off comparison
        # runs, not the panel.  The panel plots the schedule the library
        # selects by default.
        #
        # Every other name in `exclude` is a knob-forced comparison sweep that
        # bench_kccl_topo_inter_sweep.sh tags but that still matches this glob:
        # `_slices`/`_forcek` (slice count), `_mixed` (IB level in the pipeline),
        # `_qp`/`_sm` (peer-pair QP count and its stripe floor).  A forced sweep
        # landing in the panel is not a visible failure -- it just draws the
        # wrong curve -- so the list has to grow with every knob.
        dict(name="fig5b",
             kccl_src=(latest_n(csv_dir, "bench_kccl_topo_inter_N8_*.csv",
                                FIG5B_RUNS,
                                exclude=("_pfx", "_slices", "_forcek",
                                         "_mixed", "_qp", "_sm")), "bus_gbps"),
             base_src=(latest(csv_dir, "bench_nccl_*_inter_230_*.csv"),
                       "bus_gbps"),
             kccl_label="HACCL (GPU plugin)",
             base_label="NCCL",
             show_band=False,
             ceiling=25.0, ceiling_label="IB HDR peak\n(25 GB/s)"),
    ]

    tables = {}
    for s in specs:
        built = build(out_dir=out_dir, **s)
        if built:
            rows, ksrc, bsrc = built
            tables[s["name"]] = (s["kccl_label"], s["base_label"], rows, ksrc, bsrc)

    if tables and not a.no_summary:
        write_summary(os.path.join(out_dir, a.summary), tables)

    print("\n" + "=" * 64)
    for name, (kl, bl, rows, ksrc, bsrc) in tables.items():
        print(f"\n{name}   {'size':>8}  {kl:>22}  {bl:>14}  {'ratio':>7}")
        for _nb, lbl, k, b, r in rows:
            print(f"      {lbl:>8}  {k:22.3f}  {b:14.3f}  {r:6.2f}x")
    print()


if __name__ == "__main__":
    main()
