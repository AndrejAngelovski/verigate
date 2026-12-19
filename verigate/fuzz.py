"""Property testing of a contract with Hypothesis, for code the prover cannot handle."""
from __future__ import annotations

import copy
import inspect
import typing
from dataclasses import dataclass, field

from hypothesis import HealthCheck, Verbosity, given, reject, settings
from hypothesis import errors as herrors
from hypothesis import strategies as st

MAX_SAMPLES = 40


@dataclass
class FuzzResult:
    status: str  # passed | counterexample | pre_unsat | unsupported | error
    detail: str = ""
    counterexample: dict | None = None
    samples: list = field(default_factory=list)  # (inputs, result) pairs that met the contract


class _Violation(Exception):
    def __init__(self, detail: str, inputs: dict):
        super().__init__(detail)
        self.detail, self.inputs = detail, inputs


def _strategy(annotation):
    if annotation is int:
        return st.integers(min_value=-10_000, max_value=10_000)
    if annotation is float:
        return st.floats(min_value=-1e6, max_value=1e6, allow_nan=False)
    if typing.get_origin(annotation) is list:
        (inner,) = typing.get_args(annotation) or (int,)
        return st.lists(_strategy(inner), max_size=12)
    return st.from_type(annotation)


def _compile(sources: list[str]):
    return [(compile(src, "<contract>", "eval"), src) for src in sources]


def run(fn, pre: list[str], post: list[str], globs: dict, max_examples: int = 300) -> FuzzResult:
    try:
        hints = typing.get_type_hints(fn)
        params = list(inspect.signature(fn).parameters)
        missing = [p for p in params if p not in hints]
        if missing:
            return FuzzResult("unsupported", f"no type annotation on {', '.join(missing)}")
        strategy = st.fixed_dictionaries({p: _strategy(hints[p]) for p in params})
    except Exception as exc:  # unusual signatures or annotations
        return FuzzResult("unsupported", f"cannot generate inputs: {exc}")

    pre_c, post_c = _compile(pre), _compile(post)
    samples: list = []

    def prop(kw):
        inputs = copy.deepcopy(kw)
        for code, _ in pre_c:
            try:
                ok = eval(code, {**globs, **inputs})
            except Exception:
                ok = False
            if not ok:
                reject()
        try:
            result = fn(**kw)
        except Exception as exc:
            raise _Violation(f"raises {type(exc).__name__}: {exc}", inputs)
        env = {**inputs, "result": result, "__return__": result}
        for code, src in post_c:
            try:
                ok = eval(code, {**globs, **env})
            except Exception as exc:
                raise _Violation(f"post `{src}` raised {type(exc).__name__}", inputs)
            if not ok:
                raise _Violation(f"violates post: {src}", {**inputs, "returned": result})
        if len(samples) < MAX_SAMPLES:
            samples.append((inputs, result))

    test = settings(max_examples=max_examples, database=None, deadline=None, derandomize=True,
                    verbosity=Verbosity.quiet,
                    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])(given(strategy)(prop))
    try:
        test()
    except _Violation as v:
        return FuzzResult("counterexample", v.detail, v.inputs)
    except (herrors.Unsatisfiable, herrors.FailedHealthCheck):
        return FuzzResult("pre_unsat", "the preconditions rejected nearly every generated input")
    except Exception as exc:
        return FuzzResult("error", f"{type(exc).__name__}: {exc}")
    return FuzzResult("passed", f"{max_examples} generated inputs satisfied the contract", samples=samples)


def _alternatives(r):
    if isinstance(r, bool):
        return [not r]
    if isinstance(r, int):
        return [r + 1, r - 1, 0, -r, 2 * r + 3]
    if isinstance(r, float):
        return [r + 1.0, r - 1.0, 0.0]
    if isinstance(r, str):
        return ["", r + "x", r[::-1]]
    if isinstance(r, list):
        return [[], list(reversed(r)), r[:-1], r + (r[:1] or [0])]
    return []


def accepts_wrong_results(post: list[str], globs: dict, samples: list) -> tuple[int, int]:
    """Swap each real result for a different value; count how many the postconditions still accept."""
    post_c = _compile(post)
    accepted = total = 0
    for inputs, real in samples:
        for alt in _alternatives(real):
            if alt == real:
                continue
            total += 1
            env = {**copy.deepcopy(inputs), "result": alt, "__return__": alt}
            try:
                if all(eval(code, {**globs, **env}) for code, _ in post_c):
                    accepted += 1
            except Exception:
                pass
    return accepted, total
