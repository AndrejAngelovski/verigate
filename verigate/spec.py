"""Find functions in a Python file and read their contracts.

Contracts live in the docstring, one per line, in the PEP 316 style:

    pre:  lo <= hi
    post: lo <= result <= hi

`result` (or `__return__`) names the return value inside a postcondition.
"""
from __future__ import annotations

import ast
import importlib.util
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType


@dataclass
class LoopSpec:
    """Annotations on one loop, written as comments directly above it:

        # invariant: 0 <= lo <= hi + 1
        # decreases: hi - lo
        # using: sorted_pairwise(xs)
        while lo <= hi:
    """
    invariants: list[str] = field(default_factory=list)
    decreases: str | None = None
    using: list[str] = field(default_factory=list)  # lemma instances on loop state
    candidates: list[str] = field(default_factory=list)  # guessed invariants on trial (Houdini)
    synthesized: bool = False  # no annotation written: proved with invariants verigate found

    @property
    def inductive(self) -> bool:
        """Proved by invariant (rather than unrolled)?"""
        return bool(self.invariants or self.decreases or self.synthesized)


@dataclass
class Spec:
    pre: list[str] = field(default_factory=list)
    post: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    loops: dict[int, LoopSpec] = field(default_factory=dict)  # keyed by the loop's line number
    is_lemma: bool = False  # a `lemma` line: pre/post state a fact to prove, the body is unused
    using: list[str] = field(default_factory=list)  # `using: lemma(args)` lines
    decreases: str | None = None  # `decreases:` measure that proves recursion terminates

    @property
    def empty(self) -> bool:
        return not self.pre and not self.post


@dataclass
class Target:
    path: Path
    name: str
    line: int
    node: ast.FunctionDef
    spec: Spec
    module: ModuleType
    lemmas: dict = field(default_factory=dict)    # proved and unproved lemmas of the file, by name
    using: list[str] = field(default_factory=list)  # the `using:` lines that name proved lemmas
    loops: dict = field(default_factory=dict)     # loop specs whose `# using:` name proved lemmas
    callees: dict = field(default_factory=dict)   # the file's other functions, for calls
    group: set | None = None  # call-cycle members (with a measure) usable as induction hypotheses
    measure: str | None = None  # a `decreases:` measure the engine inferred (none was written)
    measure_tried: list = field(default_factory=list)  # candidates tried when inference failed


def _valid(expr: str, label: str, errors: list[str]) -> bool:
    try:
        ast.parse(expr, mode="eval")
        return True
    except SyntaxError as exc:
        errors.append(f"{label} {expr!r}: {exc.msg}")
        return False


def _is_lemma_call(expr: str) -> bool:
    call = ast.parse(expr, mode="eval").body
    return isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and not call.keywords


def lemma_name(expr: str) -> str:
    return ast.parse(expr, mode="eval").body.func.id


def parse_loop_specs(fn: ast.FunctionDef, lines: list[str], errors: list[str]) -> dict[int, LoopSpec]:
    """Read `# invariant:` / `# decreases:` / `# using:` comment lines directly above each loop."""
    out: dict[int, LoopSpec] = {}
    for node in ast.walk(fn):
        if not isinstance(node, (ast.For, ast.While)):
            continue
        spec = LoopSpec()
        i = node.lineno - 2  # 0-based index of the line above the loop header
        block = []
        while i >= 0 and lines[i].strip().startswith("#"):
            block.append(lines[i].strip().lstrip("#").strip())
            i -= 1
        for text in reversed(block):
            if text.startswith("invariant:"):
                expr = text[len("invariant:"):].strip()
                if _valid(expr, f"invariant (line {node.lineno})", errors):
                    spec.invariants.append(expr)
            elif text.startswith("decreases:"):
                expr = text[len("decreases:"):].strip()
                if _valid(expr, f"decreases (line {node.lineno})", errors):
                    spec.decreases = expr
            elif text.startswith("using:"):
                expr = text[len("using:"):].strip()
                if not _valid(expr, f"using (line {node.lineno})", errors):
                    continue
                if not _is_lemma_call(expr):
                    errors.append(f"using (line {node.lineno}) {expr!r} must call a lemma, like `sorted_pairwise(xs)`")
                    continue
                spec.using.append(expr)
        if spec.invariants or spec.decreases or spec.using:
            out[node.lineno] = spec
    return out


def parse_spec(fn: ast.FunctionDef, lines: list[str] | None = None) -> Spec:
    spec = Spec()
    for raw in (ast.get_docstring(fn) or "").splitlines():
        line = raw.strip()
        if line == "lemma":
            spec.is_lemma = True
            continue
        if line.startswith("decreases:"):
            expr = line[len("decreases:"):].strip()
            if _valid(expr, "decreases:", spec.errors):
                spec.decreases = expr
            continue
        for key, bucket in (("pre:", spec.pre), ("post:", spec.post), ("using:", spec.using)):
            if line.startswith(key):
                expr = line[len(key):].strip()
                if not _valid(expr, key, spec.errors):
                    continue
                if key == "using:" and not _is_lemma_call(expr):
                    spec.errors.append(f"using: {expr!r} must call a lemma, like `sorted_pairwise(xs)`")
                    continue
                bucket.append(expr)
    if lines is not None:
        spec.loops = parse_loop_specs(fn, lines, spec.errors)
    return spec


def load_module(path: Path) -> ModuleType:
    """Import the file under a private name. This runs the file's top-level code."""
    digest = hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:10]
    mod_spec = importlib.util.spec_from_file_location(f"verigate_target_{digest}", path)
    if mod_spec is None or mod_spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(module)
    return module


def discover(path: Path) -> list[Target]:
    source = path.read_text()
    tree = ast.parse(source, filename=str(path))
    lines = source.splitlines()
    module = load_module(path)
    return [
        Target(path, node.name, node.lineno, node, parse_spec(node, lines), module)
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    ]


def compile_function(fn: ast.FunctionDef, module: ModuleType):
    """Compile a (possibly mutated) function node against a copy of its module's globals."""
    fn = ast.fix_missing_locations(fn)
    namespace = dict(vars(module))
    code = compile(ast.Module(body=[fn], type_ignores=[]), f"<verigate {fn.name}>", "exec")
    exec(code, namespace)
    return namespace[fn.name], namespace
