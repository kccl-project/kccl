#!/usr/bin/env python3
"""Install the KCCL all-reduce backend into an existing vLLM installation.

HACCL is the name under which the KCCL library appears in the accompanying
publication; the module, class and environment-variable names keep it.

What this does, and why it is only ~20 lines of insertion:

  1. copies `lib/haccl_all_reduce.py` next to vLLM's own device
     communicators, because the hook imports it as
     `vllm.distributed.device_communicators.haccl_all_reduce` -- it has to
     live inside vLLM's module namespace, it cannot be a separate package.

  2. inserts three hooks into `cuda_communicator.py`:

       __init__     build a HacclAllreduce, but only for the TP group
       all_reduce   try HACCL first, fall through to vLLM's chain otherwise
       destroy      close it (fallback tally + IPC teardown)

     Nothing is deleted from the original file.  The fallback path needs no
     code at all: when the gate returns False the inserted `return` simply
     does not run and vLLM's own custom-all-reduce/NCCL chain continues.

Target: vLLM 0.7.3 / 0.8.5, whose `cuda_communicator.py` is ~131 lines and
whose `envs.py` has no HACCL entries -- which is why the hooks read
`os.environ` directly instead of `vllm.envs`.  (vLLM `main` registers the
variables in `envs.py` and uses `envs.VLLM_HACCL_*`; that variant lives in
the development tree, not here.)

Usage
-----
    <venv>/bin/python integrations/vllm/patch_vllm.py                # patch, idempotent
    <venv>/bin/python integrations/vllm/patch_vllm.py --module PATH  # explicit source
    <venv>/bin/python integrations/vllm/patch_vllm.py --status       # report only
    <venv>/bin/python integrations/vllm/patch_vllm.py --revert       # undo

The vLLM that gets patched is the one importable by the interpreter you run
this with.  That is deliberate: `venv-a/bin/python patch_vllm.py` patches
venv-a and nothing else, so there is no way to patch the wrong environment
by forgetting to activate something.
"""

from __future__ import annotations

import argparse
import importlib.util
import py_compile
import shutil
import sys
import tempfile
from pathlib import Path

MODULE_NAME = "haccl_all_reduce.py"
TARGET_NAME = "cuda_communicator.py"
BACKUP_SUFFIX = ".orig"

# Every inserted block carries this marker.  It is what makes the script
# idempotent and what --status looks for; do not remove it from the hooks.
MARKER = "HACCL"


# ─────────────────────────────────────────────────────────────────────────
# the three hooks
# ─────────────────────────────────────────────────────────────────────────

# Inserted at the END of CudaCommunicator.__init__, after pynccl_comm and
# ca_comm exist.  `unique_name` is a parameter of __init__, so it is in
# scope here.
HOOK_INIT = '''
        # ── HACCL (ETRI KCCL) tensor-parallel all-reduce ─────────────────
        # Only the TP group gets a communicator.  `unique_name` carries the
        # group name, and the PP/DP/EP coordinators must keep using NCCL --
        # this string test is the whole of "TP only".
        #
        # Bootstrap runs on the *gloo* CPU group on purpose: handing it the
        # NCCL group would mean needing NCCL to initialise HACCL, which is
        # circular.
        self.haccl_ar_comm = None
        if (os.environ.get("VLLM_USE_HACCL_ALLREDUCE", "0") == "1"
                and "tp" in unique_name and self.world_size > 1):
            from vllm.distributed.device_communicators.haccl_all_reduce \\
                import HacclAllreduce
            self.haccl_ar_comm = HacclAllreduce(
                group=self.cpu_group,
                device=self.device,
            )
'''

# Inserted at the START of CudaCommunicator.all_reduce, ahead of vLLM's own
# dispatch chain.
HOOK_DISPATCH = '''
        # HACCL first when enabled: the point of the integration is that
        # HACCL, not NCCL, performs the TP reduction.  When the gate says no
        # (oversized tensor, unsupported dtype, non-contiguous) this `return`
        # does not run and vLLM's own chain below handles it -- that is the
        # entire fallback mechanism, there is no other code for it.
        haccl_ar_comm = getattr(self, "haccl_ar_comm", None)
        if haccl_ar_comm is not None and haccl_ar_comm.should_haccl_ar(input_):
            return haccl_ar_comm.all_reduce(input_)
'''

# Inserted at the START of CudaCommunicator.destroy.  close() logs the
# HACCL-vs-NCCL call tally and releases the IPC scratch and semaphores.
HOOK_DESTROY = '''
        # HACCL: log the fallback tally and release IPC resources.
        if getattr(self, "haccl_ar_comm", None) is not None:
            self.haccl_ar_comm.close()
            self.haccl_ar_comm = None
'''


# ─────────────────────────────────────────────────────────────────────────
# locating things
# ─────────────────────────────────────────────────────────────────────────

def die(msg):
    print(f"[ERR] {msg}", file=sys.stderr)
    raise SystemExit(1)


def find_vllm() -> Path:
    """Directory of the vLLM package importable by *this* interpreter."""
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        die("no vllm importable by %s\n"
            "      run this with the venv's python, e.g.\n"
            "      $HOME/venv-vllm/bin/python integrations/vllm/patch_vllm.py"
            % sys.executable)
    root = Path(list(spec.submodule_search_locations)[0])
    if not (root / "distributed" / "device_communicators").is_dir():
        die(f"{root} does not look like a vLLM tree "
            "(no distributed/device_communicators)")
    return root


def vllm_version() -> str:
    try:
        import vllm
        return getattr(vllm, "__version__", "unknown")
    except Exception:
        return "unknown"


# ─────────────────────────────────────────────────────────────────────────
# tiny source surgery
#
# Anchored on `def <name>` plus indentation rather than on line numbers: the
# same script has to work on 0.7.3 and 0.8.5, whose files differ by a few
# lines, and a line-number patch that silently lands in the wrong place is
# far worse than one that refuses to apply.
# ─────────────────────────────────────────────────────────────────────────

def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip())


def _find_def(lines, name: str):
    """(index of `def name`, its indentation).  Dies unless found exactly once."""
    hits = [
        i for i, ln in enumerate(lines)
        if ln.lstrip().startswith(f"def {name}(")
    ]
    if not hits:
        die(f"could not find `def {name}(` in {TARGET_NAME} -- "
            "unexpected vLLM version?")
    if len(hits) > 1:
        die(f"found {len(hits)} definitions of `{name}` in {TARGET_NAME}; "
            "refusing to guess which one to patch")
    return hits[0], _indent_of(lines[hits[0]])


def _body_start(lines, def_idx: int) -> int:
    """First line of the body: past a multi-line signature and any docstring."""
    # Walk to the end of the signature -- the line where parentheses balance
    # and which ends in a colon.
    depth = 0
    i = def_idx
    while i < len(lines):
        depth += lines[i].count("(") - lines[i].count(")")
        if depth <= 0 and lines[i].rstrip().endswith(":"):
            break
        i += 1
    else:
        die(f"malformed signature near line {def_idx + 1} of {TARGET_NAME}")
    i += 1

    # Skip blank lines, then a docstring if present.
    j = i
    while j < len(lines) and not lines[j].strip():
        j += 1
    if j < len(lines):
        s = lines[j].lstrip()
        for q in ('"""', "'''"):
            if s.startswith(q):
                stripped = s.rstrip()
                if len(stripped) > 3 and stripped.endswith(q):
                    return j + 1                      # single-line docstring
                k = j + 1
                while k < len(lines) and q not in lines[k]:
                    k += 1
                return min(k + 1, len(lines))
    return i


def _body_end(lines, body_start: int, def_indent: int) -> int:
    """First line at or below the `def`'s indentation = end of the body."""
    i = body_start
    last = body_start
    while i < len(lines):
        ln = lines[i]
        if ln.strip() and _indent_of(ln) <= def_indent:
            break
        if ln.strip():
            last = i
        i += 1
    return last + 1


def _ensure_import_os(lines):
    """`import os` at top level, inserted before the first other import."""
    for ln in lines:
        s = ln.strip()
        if s == "import os" or s.startswith("import os "):
            return lines
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("import ") or s.startswith("from "):
            return lines[:i] + ["import os\n", "\n"] + lines[i:]
    die(f"no import block found in {TARGET_NAME}")


def apply_hooks(text: str) -> str:
    lines = text.splitlines(keepends=True)
    lines = _ensure_import_os(lines)

    plan = []

    idx, _ = _find_def(lines, "destroy")
    plan.append((_body_start(lines, idx), HOOK_DESTROY))

    idx, _ = _find_def(lines, "all_reduce")
    plan.append((_body_start(lines, idx), HOOK_DISPATCH))

    idx, indent = _find_def(lines, "__init__")
    plan.append((_body_end(lines, _body_start(lines, idx), indent), HOOK_INIT))

    # Insert bottom-up so the earlier indices stay valid.
    for at, hook in sorted(plan, key=lambda p: -p[0]):
        block = [ln + "\n" for ln in hook.strip("\n").split("\n")]
        lines = lines[:at] + block + lines[at:]

    return "".join(lines)


# ─────────────────────────────────────────────────────────────────────────
# actions
# ─────────────────────────────────────────────────────────────────────────

def compiles(path: Path) -> bool:
    """Byte-compile to a throwaway location; never touch the tree's caches."""
    with tempfile.TemporaryDirectory() as tmp:
        try:
            py_compile.compile(str(path), cfile=str(Path(tmp) / "x.pyc"),
                               doraise=True)
            return True
        except py_compile.PyCompileError as exc:
            print(f"[ERR] {path.name} does not compile:\n{exc}",
                  file=sys.stderr)
            return False


def do_status(comm_dir: Path) -> int:
    module = comm_dir / MODULE_NAME
    target = comm_dir / TARGET_NAME
    backup = comm_dir / (TARGET_NAME + BACKUP_SUFFIX)
    patched = target.is_file() and MARKER in target.read_text(encoding="utf-8")

    print(f"module   : {'present' if module.is_file() else 'MISSING'}"
          f"  {module}")
    print(f"hooks    : {'installed' if patched else 'not installed'}"
          f"  {target}")
    print(f"backup   : {'present' if backup.is_file() else 'none'}")
    if patched and backup.is_file():
        n_orig = len(backup.read_text(encoding="utf-8").splitlines())
        n_now = len(target.read_text(encoding="utf-8").splitlines())
        print(f"lines    : {n_orig} -> {n_now}"
              f"  (+{n_now - n_orig}, 0 deleted)")
    return 0 if (module.is_file() and patched) else 1


def do_patch(comm_dir: Path, source: Path) -> int:
    # 1. the bridge module
    dest = comm_dir / MODULE_NAME
    if not source.is_file():
        die(f"module source not found: {source}\n"
            "      pass it explicitly with --module PATH")
    shutil.copyfile(source, dest)
    print(f"[ok] installed {dest}")

    # 2. the hooks
    target = comm_dir / TARGET_NAME
    backup = comm_dir / (TARGET_NAME + BACKUP_SUFFIX)
    text = target.read_text(encoding="utf-8")

    if MARKER in text:
        print(f"[ok] {TARGET_NAME} already patched")
    else:
        # Back up once, and only from a pristine file.  Re-running must never
        # overwrite the pristine backup with an already-patched copy.
        if not backup.is_file():
            shutil.copyfile(target, backup)
            print(f"[ok] backup -> {backup}")
        patched = apply_hooks(text)
        target.write_text(patched, encoding="utf-8")
        n0, n1 = len(text.splitlines()), len(patched.splitlines())
        print(f"[ok] patched {target}  ({n0} -> {n1} lines, 0 deleted)")

    # 3. both must still compile -- a patch that lands in the wrong place
    #    usually shows up here rather than 40 minutes into a benchmark.
    if not (compiles(dest) and compiles(target)):
        return 1
    print("[ok] both files compile")
    return 0


def do_revert(comm_dir: Path) -> int:
    target = comm_dir / TARGET_NAME
    backup = comm_dir / (TARGET_NAME + BACKUP_SUFFIX)
    module = comm_dir / MODULE_NAME

    if backup.is_file():
        shutil.copyfile(backup, target)
        print(f"[ok] restored {target} from {backup.name}")
    else:
        print(f"[warn] no {backup.name}; leaving {TARGET_NAME} as is")

    if module.is_file():
        module.unlink()
        print(f"[ok] removed {module}")
    else:
        print(f"[ok] {MODULE_NAME} already absent")

    return 0 if compiles(target) else 1


# ─────────────────────────────────────────────────────────────────────────

def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(
        description="Install the KCCL (HACCL) all-reduce backend into the vLLM "
                    "importable by this interpreter.")
    ap.add_argument("--module", type=Path, default=here / "lib" / MODULE_NAME,
                    help=f"source of {MODULE_NAME} (default: ./lib/)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--revert", action="store_true",
                   help="restore the original file and remove the module")
    g.add_argument("--status", action="store_true",
                   help="report installation state and exit")
    args = ap.parse_args()

    root = find_vllm()
    comm_dir = root / "distributed" / "device_communicators"
    print(f"vllm {vllm_version()} at {root}")

    if args.status:
        return do_status(comm_dir)
    if args.revert:
        return do_revert(comm_dir)
    return do_patch(comm_dir, args.module.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
