"""Console, JSON and Markdown output."""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from dataclasses import asdict

from .engine import ORDER, FunctionReport, Options

_COLOR = {"COUNTEREXAMPLE": "31", "VACUOUS": "31", "SPEC_ERROR": "31", "ERROR": "31", "UNPROVED": "31",
          "WEAK": "33", "NO_SPEC": "33", "TESTED": "36", "BOUNDED": "32", "PROVED": "32"}


def _strength(r: FunctionReport) -> str:
    return "-" if r.strength is None else f"{r.strength:.2f}"


def _cx(r: FunctionReport) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in (r.counterexample or {}).items())


def console(reports: list[FunctionReport], opts: Options, stream=sys.stdout) -> None:
    color = stream.isatty() and not os.environ.get("NO_COLOR")
    paint = (lambda v: f"\033[{_COLOR[v]}m{v:<14}\033[0m") if color else (lambda v: f"{v:<14}")  # noqa: E731
    width = max([len(r.function) for r in reports] + [8])
    mwidth = max([len(r.method) for r in reports] + [16])
    print(f"{'FUNCTION':<{width}}  {'VERDICT':<14}  {'METHOD':<{mwidth}}  STRENGTH  DETAIL", file=stream)
    for r in reports:
        mark = " (gate)" if r.fails(opts) else ""
        print(f"{r.function:<{width}}  {paint(r.verdict)}  {r.method:<{mwidth}}  {_strength(r):<8}  {r.detail}{mark}",
              file=stream)
        if r.counterexample:
            print(f"{'':<{width}}    counterexample: {_cx(r)}", file=stream)
        for s in r.survivors[:3]:
            print(f"{'':<{width}}    still passes: {s}", file=stream)
        for n in r.notes:
            print(f"{'':<{width}}    note: {n}", file=stream)
    counts = Counter(r.verdict for r in reports)
    failed = sum(r.fails(opts) for r in reports)
    summary = ", ".join(f"{counts[v]} {v}" for v in ORDER if counts[v])
    print(f"\n{len(reports)} functions: {summary}. Gate: {'FAIL' if failed else 'PASS'}"
          f"{f' ({failed} blocking)' if failed else ''}", file=stream)


def to_json(reports: list[FunctionReport], opts: Options) -> str:
    return json.dumps({
        "gate": "fail" if any(r.fails(opts) for r in reports) else "pass",
        "options": asdict(opts),
        "functions": [{**asdict(r), "blocking": r.fails(opts)} for r in reports],
    }, indent=2, default=str)


def to_markdown(reports: list[FunctionReport], opts: Options) -> str:
    failed = [r for r in reports if r.fails(opts)]
    counts = Counter(r.verdict for r in reports)
    lines = [
        f"## verigate: {'❌ blocked' if failed else '✅ passed'}",
        "",
        f"{len(reports)} functions checked · " + " · ".join(f"{counts[v]} {v}" for v in ORDER if counts[v]),
        "",
        "| Function | Verdict | Method | Spec strength | Detail |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in reports:
        verdict = f"**{r.verdict}**" if r.fails(opts) else r.verdict
        lines.append(f"| `{r.function}` ({r.file}:{r.line}) | {verdict} | {r.method} | {_strength(r)} | "
                     f"{r.detail.replace('|', '\\|')} |")
    detailed = [r for r in reports if r.counterexample or r.survivors or r.notes]
    if detailed:
        lines += ["", "### Evidence", ""]
        for r in detailed:
            lines.append(f"**`{r.function}`**")
            if r.counterexample:
                lines.append(f"- Counterexample: `{_cx(r)}`")
            for s in r.survivors[:5]:
                lines.append(f"- Edit that still passes the contract: `{s}`")
            for n in r.notes:
                lines.append(f"- {n}")
            lines.append("")
    return "\n".join(lines) + "\n"
