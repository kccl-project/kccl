#!/usr/bin/env python3
"""fig4_bestof.py -- derive the best-of panel inputs from a merged Fig. 4 sweep.

Produces the panel input CSVs for Fig. 4(a) and 4(b) of the CAL paper from the
long-format CSV written by bench_fig4_bestof.sh.

Why this step exists
--------------------
Which single-copy mechanism is fastest flips with message size.  A baseline
fixed to one configuration pairs HACCL with a weak opponent somewhere on the
curve, so for every size the configuration that gave **Open MPI** its best
result is selected, and the HACCL value is taken from **the same run** so the
two numbers stay a pair.

  Selection rule:
    1. per size and configuration, take the median of mpi_gbps over the reps
    2. per size, adopt the configuration with the largest median
    3. for every rep, copy that adopted configuration's row unchanged

Step 2 is per size, not per repetition.  An argmax taken separately in every
repetition lets one outlying run change that repetition's baseline, so the
panel's band would mix "difference between configurations" with "run-to-run
noise".  Fixing the configuration by its median first means the band shows
only the run-to-run spread of the one adopted configuration.  (Example: at
256 KB one rep may show nosmsc 19.26 > xpmem 19.00, but if xpmem has the
larger median, that rep still uses the xpmem row.)

"The same run" is essential.  Taking the best HACCL value and the best Open MPI
value from different runs means the two numbers were not measured under the
same conditions, and their ratio loses its meaning.

Usage
-----
    # write the panel inputs
    python3 fig4_bestof.py MERGED.csv --tag intra_N4        --out-dir ../results
    python3 fig4_bestof.py MERGED.csv --tag inter_bestof_N8 --out-dir ../results

    # compare against existing panel inputs (checks the rule, writes nothing)
    python3 fig4_bestof.py MERGED.csv --tag intra_N4 --verify ../results

Input CSV (long format, written by bench_fig4_bestof.sh):
    config,size_label,size_bytes,nelem,rep,kccl_us,mpi_us,kccl_gbps,mpi_gbps,status

Output CSV (the format gen_paper_figs.py reads):
    size_bytes,size_label,nelem,kccl_avg_us,mpi_avg_us,
    kccl_bus_gbps,mpi_bus_gbps,pass,mode
  File name: bench_cpu_shm_<tag>_<ts>_r<rep>.csv
"""

import argparse
import csv
import os
import sys
from collections import defaultdict

OUT_FIELDS = ["size_bytes", "size_label", "nelem",
              "kccl_avg_us", "mpi_avg_us",
              "kccl_bus_gbps", "mpi_bus_gbps", "pass", "mode"]


def read_merged(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"[ERROR] empty file: {path}")
    need = {"config", "size_label", "size_bytes", "nelem",
            "rep", "kccl_us", "mpi_us", "kccl_gbps", "mpi_gbps", "status"}
    missing = need - set(rows[0])
    if missing:
        sys.exit(f"[ERROR] {path} is missing columns: {sorted(missing)}")
    return rows


def _median(vals):
    """Middle element after sorting.  With an even count the upper median is
    used, matching how bench_cpu_shm_sweep.sh picks its median run."""
    s = sorted(vals)
    return s[len(s) // 2] if len(s) % 2 else s[len(s) // 2]


def pick_bestof(rows):
    """Return ((rep, size_bytes) -> adopted row, size_bytes -> adopted config)."""
    # Failed runs are not candidates.  Selecting a row whose status is not
    # PASS would put the bandwidth of an incorrect run into the panel.
    clean = []
    for r in rows:
        if r["status"] != "PASS":
            continue
        try:
            float(r["mpi_gbps"]), float(r["kccl_gbps"])
        except (ValueError, TypeError):
            continue
        clean.append(r)

    # 1. median mpi_gbps per (size, configuration)
    by_size_cfg = defaultdict(list)
    for r in clean:
        by_size_cfg[(int(r["size_bytes"]), r["config"])].append(float(r["mpi_gbps"]))

    # 2. per size, the configuration with the largest median
    adopted = {}
    med_by_size = defaultdict(dict)
    for (sz, cfg), vals in by_size_cfg.items():
        med_by_size[sz][cfg] = _median(vals)
    for sz, cfgs in med_by_size.items():
        adopted[sz] = max(cfgs.items(), key=lambda kv: kv[1])[0]

    # 3. that configuration's row in every repetition
    best = {}
    for r in clean:
        sz = int(r["size_bytes"])
        if r["config"] == adopted[sz]:
            best[(int(r["rep"]), sz)] = r
    return best, adopted


def emit(best, tag, out_dir, ts, dry_run=False):
    mode = "cpu-shm-" + tag.replace("_", "-")
    reps = sorted({k[0] for k in best})
    sizes = sorted({k[1] for k in best})
    written = []

    for rep in reps:
        out_rows = []
        for sz in sizes:
            r = best.get((rep, sz))
            if r is None:
                continue
            out_rows.append({
                "size_bytes":    r["size_bytes"],
                "size_label":    r["size_label"],
                "nelem":         r["nelem"],
                "kccl_avg_us":   f'{float(r["kccl_us"]):.3f}',
                "mpi_avg_us":    f'{float(r["mpi_us"]):.3f}',
                "kccl_bus_gbps": f'{float(r["kccl_gbps"]):.4f}',
                "mpi_bus_gbps":  f'{float(r["mpi_gbps"]):.4f}',
                "pass":          r["status"],
                "mode":          mode,
            })
        name = f"bench_cpu_shm_{tag}_{ts}_r{rep}.csv"
        path = os.path.join(out_dir, name)
        if not dry_run:
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=OUT_FIELDS)
                w.writeheader()
                w.writerows(out_rows)
            print(f"  wrote {name}  ({len(out_rows)} sizes)")
        written.append((name, out_rows))
    return written


def verify(written, ref_dir):
    """Compare value by value against existing panel inputs."""
    ok = bad = missing = 0
    for name, rows in written:
        ref = os.path.join(ref_dir, name)
        if not os.path.isfile(ref):
            print(f"  [skip] no reference file: {name}")
            missing += 1
            continue
        with open(ref, newline="", encoding="utf-8") as f:
            ref_rows = list(csv.DictReader(f))
        if len(ref_rows) != len(rows):
            print(f"  [FAIL] {name}: {len(rows)} rows vs {len(ref_rows)}")
            bad += 1
            continue
        diffs = []
        for got, want in zip(rows, ref_rows):
            for k in OUT_FIELDS:
                if got[k] != want[k]:
                    diffs.append(f"{want['size_label']}.{k}: "
                                 f"{got[k]} != {want[k]}")
        if diffs:
            print(f"  [FAIL] {name}")
            for d in diffs[:6]:
                print(f"         {d}")
            bad += 1
        else:
            print(f"  [OK]   {name}")
            ok += 1
    print(f"\n  result: {ok} match / {bad} differ / {missing} without reference")
    return 0 if bad == 0 else 1


def main():
    ap = argparse.ArgumentParser(
        description="Select the best-of Open MPI baseline per message size "
                    "(Fig. 4(a)/(b) panel inputs).")
    ap.add_argument("merged", help="long-format CSV written by bench_fig4_bestof.sh")
    ap.add_argument("--tag", required=True,
                    choices=("intra_N4", "inter_bestof_N8"),
                    help="file name tag of the panel inputs (must match the "
                         "globs in gen_paper_figs.py)")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--ts", default=None,
                    help="file name timestamp (default: taken from the merged "
                         "file name)")
    ap.add_argument("--verify", metavar="REF_DIR", default=None,
                    help="write nothing; compare against the panel inputs "
                         "already in REF_DIR")
    a = ap.parse_args()

    rows = read_merged(a.merged)

    ts = a.ts
    if ts is None:
        # fig4b_merged_<YYYYmmdd>_<HHMMSS>.csv -> <YYYYmmdd>_<HHMMSS>
        base = os.path.basename(a.merged).rsplit(".", 1)[0]
        parts = base.split("_")
        ts = "_".join(parts[-2:]) if len(parts) >= 2 else "unknown"

    best, adopted = pick_bestof(rows)
    if not best:
        sys.exit("[ERROR] no PASS rows")

    # Record which configuration became the baseline at each size, so the
    # provenance of every panel point is in the log.
    label_of = {int(r["size_bytes"]): r["size_label"] for r in rows}
    print(f"[{a.tag}] ts={ts}  adopted configuration per size (Open MPI baseline):")
    for sz in sorted(adopted):
        print(f"    {label_of.get(sz, sz):>6}  {adopted[sz]}")

    if a.verify:
        written = emit(best, a.tag, a.out_dir, ts, dry_run=True)
        return verify(written, a.verify)

    os.makedirs(a.out_dir, exist_ok=True)
    emit(best, a.tag, a.out_dir, ts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
