#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 ETRI (Electronics and Telecommunications Research Institute)
"""Repository health check for KCCL.

  collect  Turn build/test logs and static checks into a findings file.
  sync     Open, reopen, update or close GitHub issues so that they match
           the findings. Each issue carries a hidden marker with the id of
           its finding; an open issue whose finding is no longer reproduced
           is closed, a closed one that comes back is reopened.

Used by .github/workflows/health-check.yml (weekly) and ci.yml (docs only).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MARK = "kccl-health"
MARK_RE = re.compile(r"<!-- %s:(\S+) -->" % MARK)

LABELS = {
    "health-check": ("5319e7", "Opened and closed by the weekly health check"),
    "bug":          ("d73a4a", "Something isn't working"),
    "build":        ("fbca04", "Build system and compiler diagnostics"),
    "test":         ("0e8a16", "Tests"),
    "documentation": ("0075ca", "Improvements or additions to documentation"),
    "scripts":      ("c5def5", "Benchmark and helper scripts"),
}
CATEGORY_LABELS = {
    "warn":       ["health-check", "build"],
    "build":      ["health-check", "bug", "build"],
    "test":       ["health-check", "bug", "test"],
    "docs":       ["health-check", "documentation"],
    "shellcheck": ["health-check", "scripts"],
}

DIAG_RE = re.compile(
    r"^(?P<file>[^\s:][^:]*):(?P<line>\d+):(?:(?P<col>\d+):)? "
    r"(?P<kind>warning|error): (?P<msg>.*?)(?: \[(?P<flag>-W[^\]]+)\])?$")


# --------------------------------------------------------------------------
# helpers

def tracked(pattern):
    out = subprocess.run(["git", "ls-files", pattern], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line]


def rel(path):
    """Repository-relative path, or None for files outside the repository."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return None


def read_status(path):
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def finding(fid, title, summary, details):
    return {"id": fid, "category": fid.split(":", 1)[0], "title": title,
            "summary": summary, "details": details}


# --------------------------------------------------------------------------
# collectors; each returns (findings, complete)

def collect_builds(logs):
    """Compiler warnings grouped by (flag, file), and failed builds."""
    builds = sorted(logs.glob("build-*.log"))
    if not builds:
        return [], {"warn": False, "build": False}

    findings, warns = [], {}
    all_ok = True
    for log in builds:
        name = log.stem[len("build-"):]
        status = read_status(log.with_suffix(".status"))
        text = log.read_text(errors="replace")
        errors = []
        for raw in text.splitlines():
            m = DIAG_RE.match(raw.strip())
            if not m:
                continue
            f = rel(m["file"])
            if f is None:
                continue
            flag = re.sub(r"^-Werror=", "-W", m["flag"] or "")
            if m["kind"] == "error":
                errors.append(f"{f}:{m['line']}: {m['msg']}" + (f" [{flag}]" if flag else ""))
                continue
            w = warns.setdefault((flag or "-W", f), {"lines": {}, "builds": set()})
            w["lines"][int(m["line"])] = m["msg"]
            w["builds"].add(name)
        if status != 0:
            all_ok = False
            tail = "\n".join(text.splitlines()[-30:])
            details = ""
            if errors:
                details += "Errors:\n\n" + "\n".join(f"- `{e}`" for e in dict.fromkeys(errors)) + "\n\n"
            details += f"Last lines of the build log:\n\n```\n{tail}\n```"
            findings.append(finding(
                f"build:{name}", f"Build fails with {name}",
                f"The CPU/NPU/DPU build (`-DKCCL_BUILD_GPU_PLUGIN=OFF "
                f"-DKCCL_BUILD_NPU_PLUGIN=ON -DKCCL_BUILD_DPU_PLUGIN=ON`) "
                f"fails with **{name}** (exit status {status}).", details))

    for (flag, f), w in sorted(warns.items()):
        lines = "\n".join(f"- `{f}:{n}`: {msg}" for n, msg in sorted(w["lines"].items()))
        findings.append(finding(
            f"warn:{flag}:{f}", f"`{flag}` warnings in {f}",
            f"Building with `-Wall -Wextra` reports `{flag}` in `{f}` "
            f"({', '.join(sorted(w['builds']))}).", lines))

    # Warnings can only be declared gone when every build ran to the end.
    return findings, {"warn": all_ok, "build": True}


def collect_tests(logs):
    log = logs / "ctest.log"
    if not log.exists():
        return [], {"test": False}
    status = read_status(logs / "ctest.status")
    text = log.read_text(errors="replace")
    lines = text.splitlines()
    failed = []
    if "The following tests FAILED:" in text:
        part = text.split("The following tests FAILED:", 1)[1]
        failed = re.findall(r"^\s*\d+ - (\S+) \(([^)]*)\)", part, re.M)

    findings = []
    for name, why in failed:
        out = []
        for i, line in enumerate(lines):
            if re.search(r"Test\s+#\d+: %s " % re.escape(name), line):
                out.append(line.strip())
                for nxt in lines[i + 1:i + 61]:
                    if re.match(r"^\s+Start\s+\d+:", nxt) or "tests passed" in nxt:
                        break
                    out.append(nxt)
                break
        findings.append(finding(
            f"test:{name}", f"Test `{name}` fails",
            f"`ctest` reports **{name}** as {why} on the CPU/NPU/DPU build (GCC 13).",
            "```\n" + "\n".join(out) + "\n```" if out else ""))
    return findings, {"test": status == 0 or bool(failed)}


def slugify(text):
    text = re.sub(r"<[^>]+>", "", text).strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def md_lines(text):
    """Lines of a Markdown file outside fenced code blocks."""
    fenced = False
    for n, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        if not fenced:
            yield n, line


def md_anchors(text):
    seen, out = {}, set()
    for _, line in md_lines(text):
        m = re.match(r"^#{1,6}\s+(.*?)\s*#*\s*$", line)
        if m:
            s = slugify(m[1])
            k = seen.get(s, 0)
            out.add(s if k == 0 else f"{s}-{k}")
            seen[s] = k + 1
    return out


LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def collect_docs():
    """Relative links and #anchors in tracked Markdown files that do not resolve."""
    findings = []
    anchor_cache = {}

    def anchors(path):
        if path not in anchor_cache:
            anchor_cache[path] = md_anchors(path.read_text(errors="replace"))
        return anchor_cache[path]

    for md in tracked("*.md"):
        src = ROOT / md
        broken = []
        for n, line in md_lines(src.read_text(errors="replace")):
            for target in LINK_RE.findall(line):
                if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I):   # http:, mailto:, ...
                    continue
                path, _, anchor = target.partition("#")
                dest = src if not path else (src.parent / path)
                if not dest.exists():
                    broken.append(f"- line {n}: `{target}` — file not found")
                elif anchor and dest.suffix == ".md" and anchor not in anchors(dest.resolve()):
                    broken.append(f"- line {n}: `{target}` — no heading `#{anchor}`")
        if broken:
            findings.append(finding(
                f"docs:{md}", f"Broken links in {md}",
                f"`{md}` has links that do not resolve.", "\n".join(broken)))
    return findings, {"docs": True}


def collect_shellcheck():
    exe = shutil.which("shellcheck")
    files = tracked("*.sh")
    if not exe:
        return [], {"shellcheck": False}
    if not files:
        return [], {"shellcheck": True}
    r = subprocess.run([exe, "-S", "warning", "-f", "json1", *files], cwd=ROOT,
                       capture_output=True, text=True)
    try:
        comments = json.loads(r.stdout or "{}").get("comments", [])
    except json.JSONDecodeError:
        return [], {"shellcheck": False}
    by_file = {}
    for c in comments:
        by_file.setdefault(c["file"], []).append(c)
    findings = []
    for f, cs in sorted(by_file.items()):
        lines = "\n".join(
            f"- line {c['line']}: [SC{c['code']}](https://www.shellcheck.net/wiki/SC{c['code']}) "
            f"{c['message']}" for c in sorted(cs, key=lambda c: c["line"]))
        findings.append(finding(
            f"shellcheck:{f}", f"ShellCheck warnings in {f}",
            f"`shellcheck -S warning` reports {len(cs)} issue(s) in `{f}`.", lines))
    return findings, {"shellcheck": True}


def cmd_collect(args):
    only = set(args.only.split(",")) if args.only else None
    logs = Path(args.logs) if args.logs else None
    findings, complete = [], {}

    def run(name, fn, *a):
        if only is None or name in only:
            f, c = fn(*a)
            findings.extend(f)
            complete.update(c)

    if logs:
        run("build", collect_builds, logs)
        run("test", collect_tests, logs)
    run("docs", collect_docs)
    run("shellcheck", collect_shellcheck)

    Path(args.out).write_text(json.dumps({"findings": findings, "complete": complete}, indent=2))
    print(f"{len(findings)} finding(s); complete: {complete}")
    for f in findings:
        print(f"  {f['id']}")
        if args.fail_on_findings:
            print("    " + f["details"].replace("\n", "\n    "))
    return 1 if args.fail_on_findings and findings else 0


# --------------------------------------------------------------------------
# sync

def gh(*args, body=None):
    r = subprocess.run(["gh", *args], input=body, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"gh {' '.join(args)} failed:\n{r.stderr}")
    return r.stdout


def compose(f, repo):
    where = "the weekly health check"
    if repo:
        where = (f"the weekly [health check](https://github.com/{repo}/blob/main/"
                 f".github/workflows/health-check.yml)")
    parts = [f["summary"]]
    if f["details"]:
        parts.append(f["details"])
    parts.append("---\n"
                 f"_Opened by {where}._ It is closed automatically once the check no "
                 "longer reproduces it; reference it from the fixing PR with "
                 "`Fixes #<issue number>`.")
    parts.append(f"<!-- {MARK}:{f['id']} -->")
    return "\n\n".join(parts) + "\n"


def cmd_sync(args):
    data = json.loads(Path(args.findings).read_text())
    findings = {f["id"]: f for f in data["findings"]}
    complete = data["complete"]
    repo = os.environ.get("GH_REPO", "")
    sha = (os.environ.get("GITHUB_SHA") or subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip())[:7]
    run = os.environ.get("RUN_URL", "")
    ref = f"{sha} ({run})" if run else sha
    dry = args.dry_run

    def act(desc, *gh_args, body=None):
        print(("[dry-run] " if dry else "") + desc)
        if not dry:
            gh(*gh_args, body=body)

    if args.existing:
        existing = json.loads(Path(args.existing).read_text())
    else:
        existing = json.loads(gh("issue", "list", "--label", "health-check", "--state", "all",
                                 "--limit", "1000", "--json", "number,state,title,body"))
    by_id = {}
    for issue in sorted(existing, key=lambda i: i["number"]):
        m = MARK_RE.search(issue.get("body") or "")
        if m:
            by_id[m[1]] = issue      # the newest issue wins

    if not dry:
        for name, (color, desc) in LABELS.items():
            gh("label", "create", name, "--color", color, "--description", desc, "--force")

    created = 0
    for fid, f in findings.items():
        body = compose(f, repo)
        issue = by_id.get(fid)
        if issue is None:
            if created >= args.max_new:
                print(f"skip (max {args.max_new} new issues per run): {fid}")
                continue
            labels = [x for lab in CATEGORY_LABELS[f["category"]] for x in ("--label", lab)]
            act(f"create: {f['title']}", "issue", "create", "--title", f["title"],
                "--body-file", "-", *labels, body=body)
            created += 1
            continue
        n = str(issue["number"])
        if issue["state"] == "CLOSED":
            act(f"reopen #{n}: {f['title']}", "issue", "reopen", n,
                "--comment", f"Reproduced again by the health check on {ref}.")
        if (issue.get("body") or "").strip() != body.strip():
            act(f"update #{n}: {f['title']}", "issue", "edit", n, "--body-file", "-", body=body)

    for fid, issue in by_id.items():
        if issue["state"] != "OPEN" or fid in findings:
            continue
        cat = fid.split(":", 1)[0]
        if not complete.get(cat):
            print(f"keep #{issue['number']} open: '{cat}' check did not run to completion")
            continue
        act(f"close #{issue['number']}: {issue['title']}", "issue", "close", str(issue["number"]),
            "--reason", "completed",
            "--comment", f"No longer reproduced by the health check on {ref}. Closing.")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--logs", help="directory with build-<name>.log/.status and ctest.log/.status")
    c.add_argument("--only", help="comma-separated subset of build,test,docs,shellcheck")
    c.add_argument("--out", default="findings.json")
    c.add_argument("--fail-on-findings", action="store_true")
    s = sub.add_parser("sync")
    s.add_argument("findings")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--existing", help="JSON issue list to use instead of querying GitHub")
    s.add_argument("--max-new", type=int, default=20)
    a = ap.parse_args()
    return cmd_collect(a) if a.cmd == "collect" else cmd_sync(a)


if __name__ == "__main__":
    sys.exit(main())
