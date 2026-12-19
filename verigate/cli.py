"""verigate: a CI gate that checks AI-written Python against its contracts."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from . import report
from .engine import Options, check_paths


def _python_files(args: list[str]) -> list[Path]:
    out: list[Path] = []
    for a in args:
        p = Path(a)
        out += sorted(p.rglob("*.py")) if p.is_dir() else [p]
    return [p for p in out if p.suffix == ".py" and p.exists()]


def _changed_since(ref: str) -> list[str]:
    names = subprocess.run(["git", "diff", "--name-only", "--diff-filter=AM", f"{ref}...HEAD"],
                           capture_output=True, text=True, check=True).stdout.split()
    return [n for n in names if n.endswith(".py")]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="verigate", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="check files or folders")
    c.add_argument("paths", nargs="*", help="Python files or folders")
    c.add_argument("--changed-since", metavar="REF", help="also check .py files changed since this git ref")
    c.add_argument("--json", metavar="FILE", help="write a JSON report")
    c.add_argument("--markdown", metavar="FILE", help="write a Markdown report (e.g. for a PR comment)")
    c.add_argument("--examples", type=int, default=300, help="generated inputs per function (default 300)")
    c.add_argument("--min-strength", type=float, default=0.8,
                   help="share of behaviour-changing edits the contract must reject (default 0.8)")
    c.add_argument("--loop-bound", type=int, default=5,
                   help="loop iterations the prover unrolls; longer runs are not covered (default 5)")
    c.add_argument("--list-bound", type=int, default=8,
                   help="list size for the bounded retry when Z3 cannot decide the general case (default 8)")
    c.add_argument("--strict", action="store_true", help="WEAK contracts fail the gate")
    c.add_argument("--require-specs", action="store_true", help="functions without contracts fail the gate")
    a = ap.parse_args(argv)

    targets = list(a.paths)
    if a.changed_since:
        targets += _changed_since(a.changed_since)
    files = _python_files(targets)
    if not files:
        print("verigate: no Python files to check", file=sys.stderr)
        return 0

    opts = Options(examples=a.examples, mutant_examples=max(50, a.examples // 3), min_strength=a.min_strength,
                   strict=a.strict, require_specs=a.require_specs, loop_bound=a.loop_bound,
                   list_bound=a.list_bound)
    reports = check_paths(files, opts)
    report.console(reports, opts)
    if a.json:
        Path(a.json).write_text(report.to_json(reports, opts))
    if a.markdown:
        Path(a.markdown).write_text(report.to_markdown(reports, opts))
    return 1 if any(r.fails(opts) for r in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
