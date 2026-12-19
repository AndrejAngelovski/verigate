"""Run every check on every function and reduce the evidence to one verdict each."""
from __future__ import annotations

import ast
import copy
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

from . import fuzz
from .mutate import mutants
from .prover import ProofResult, Prover
from .spec import LoopSpec, Target, compile_function, discover, lemma_name

# Verdicts, worst first.
COUNTEREXAMPLE = "COUNTEREXAMPLE"  # the code breaks its contract; a concrete input shows how
VACUOUS = "VACUOUS"                # the contract cannot fail, so passing it means nothing
SPEC_ERROR = "SPEC_ERROR"          # a contract line does not parse
ERROR = "ERROR"                    # the checker itself could not run the function
UNPROVED = "UNPROVED"              # a lemma that verigate could not prove: an unchecked claim
WEAK = "WEAK"                      # changed code still passes: the contract misses intent
NO_SPEC = "NO_SPEC"                # nothing to check against
TESTED = "TESTED"                  # held on every generated input; not a proof
BOUNDED = "BOUNDED"                # proved for every input whose loops stay within the bound
PROVED = "PROVED"                  # holds on every valid input, proved by Z3

ORDER = [COUNTEREXAMPLE, VACUOUS, SPEC_ERROR, ERROR, UNPROVED, WEAK, NO_SPEC, TESTED, BOUNDED, PROVED]


@dataclass
class Options:
    examples: int = 300
    mutant_examples: int = 120
    min_strength: float = 0.8
    loop_bound: int = 5
    list_bound: int = 8          # list size for the bounded retry when Z3 cannot decide the general case
    strict: bool = False         # WEAK fails the gate
    require_specs: bool = False  # NO_SPEC fails the gate


@dataclass
class FunctionReport:
    file: str
    function: str
    line: int
    verdict: str
    method: str = "-"
    detail: str = ""
    counterexample: dict | None = None
    strength: float | None = None
    killed: int = 0
    survived: int = 0
    equivalent: int = 0
    survivors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    contract_proved: bool = False  # proved for every valid input: callers may rely on the contract
    relied_on: list[str] = field(default_factory=list)  # other functions whose contracts the proof assumed

    def fails(self, opts: Options) -> bool:
        if self.verdict in (COUNTEREXAMPLE, VACUOUS, SPEC_ERROR, ERROR, UNPROVED):
            return True
        return (self.verdict == WEAK and opts.strict) or (self.verdict == NO_SPEC and opts.require_specs)


MUTATION_LIST_BOUND = 4  # mutants are a heuristic signal; small lists keep dozens of proofs fast
MUTATION_INLINE_DEPTH = 2  # likewise shallow call inlining: nested recursion (Ackermann) grows fast


def _facts(t: Target) -> dict:
    """Prover arguments that bring in the file's proved lemmas (docstring and loop `using:`
    lines) and the loop annotations."""
    return dict(lemmas=t.lemmas, using=t.using, loop_specs=t.loops, callees=t.callees,
                decreases=_measure(t), group=t.group)


def _keep_proved(t: Target, rep: FunctionReport, lines: list[str], where: str = "") -> list[str]:
    """The `using:` lines that name a proved lemma; a note for each one that does not."""
    ok = []
    for src in lines:
        name = lemma_name(src)
        lemma = t.lemmas.get(name)
        if lemma is None:
            why = "is not a lemma defined above it" if t.spec.is_lemma else "is not a lemma in this file"
            rep.notes.append(f"`using: {src}`{where} ignored: `{name}` {why}")
        elif not lemma.proved:
            rep.notes.append(f"`using: {src}`{where} ignored: lemma `{name}` is not proved")
        else:
            ok.append(src)
    return ok


def _usable(t: Target, rep: FunctionReport) -> list[str]:
    """Filter the docstring's `using:` lines, and set `t.loops` to the loop annotations with only
    the `# using:` comments that name proved lemmas. Returns the docstring lines kept."""
    t.loops = {
        line: dataclasses.replace(spec, using=_keep_proved(t, rep, spec.using, f" (loop on line {line})"))
        for line, spec in t.spec.loops.items()
    }
    return _keep_proved(t, rep, t.spec.using)


@dataclass
class _Lemma:
    node: ast.FunctionDef
    spec: object
    proved: bool


def check_lemma(t: Target, opts: Options) -> FunctionReport:
    rep = FunctionReport(str(t.path), t.name, t.line, PROVED, method="lemma")
    if t.spec.errors:
        rep.verdict, rep.detail = SPEC_ERROR, "; ".join(t.spec.errors)
        return rep
    t.using = _usable(t, rep)
    r = Prover(t.node, t.spec.pre, t.spec.post, **_facts(t)).prove_lemma()
    if r.status == "proved":
        rep.detail = f"holds for every input ({r.detail})"
        return rep
    if r.status == "counterexample":
        rep.verdict, rep.detail, rep.counterexample = COUNTEREXAMPLE, r.detail, r.counterexample
        return rep
    rep.verdict, rep.detail = UNPROVED, r.detail
    return rep


def _has_lists(t: Target) -> bool:
    return any(a.annotation is not None and ast.unparse(a.annotation).startswith("list")
               for a in t.node.args.args)


def _prove(t: Target, opts: Options, rep: FunctionReport) -> tuple[Prover, ProofResult]:
    """Try proof strategies from strongest to weakest; stop at the first decisive answer.

    1. loop invariants (if any loop has them): a full proof for every iteration count
    2. loops unrolled up to loop_bound
    3./4. the same two with lists capped at list_bound, when quantified list contracts leave Z3
          undecided in general
    A failed invariant is a fact about the annotation, not the code, so it only adds a note."""
    spec, k, n = t.spec, opts.loop_bound, opts.list_bound
    plans = []
    inductive = any(loop.inductive for loop in t.loops.values())
    if inductive:
        plans.append(("invariants", dict(use_invariants=True, loop_bound=k)))
    plans.append(("unrolled", dict(use_invariants=False, loop_bound=k)))
    if _has_lists(t):
        if inductive:
            plans.append(("invariants", dict(use_invariants=True, loop_bound=max(k, n), list_bound=n)))
        plans.append(("unrolled", dict(use_invariants=False, loop_bound=max(k, n), list_bound=n)))
    result = None
    for label, cfg in plans:
        prover = Prover(t.node, spec.pre, spec.post, **_facts(t), **cfg)
        result = prover.analyse()
        if result.status in ("contract_failed", "measure_failed"):
            # A contract (a callee's, or the function's own for recursion) was too weak, or the
            # recursion measure does not decrease: look inside the calls instead.
            rep.notes.append(f"{result.detail}; inlined the calls instead")
            prover = Prover(t.node, spec.pre, spec.post, use_contracts=False, **_facts(t), **cfg)
            result = prover.analyse()
        if result.status in ("proved", "counterexample", "pre_unsat"):
            return prover, result
        bounded = f" with lists of at most {n} items" if cfg.get("list_bound") else ""
        if result.status == "invariant_failed":
            # Too weak written invariants can often be completed by guessed ones (Houdini).
            found = _strengthen(t, opts, cfg, lambda p, r: r.status == "proved") if cfg.get("use_invariants") else None
            if found:
                prover, result, kept = found
                rep.notes.append(_strengthened_note(kept))
                return prover, result
            rep.notes.append(f"{result.detail}; checked the loops by unrolling instead")
        elif result.status == "unknown":
            rep.notes.append(f"{label} proof{bounded} undecided: {result.detail}")
        elif result.status == "unsupported" and label == "invariants" and not cfg.get("list_bound"):
            rep.notes.append(f"loop invariants not used: {result.detail}")
    return prover, result


def _reference(t: Target, original: Prover, opts: Options) -> Prover | None:
    """A proved, unrolled (havoc-free) version of the function for spec-strength questions:
    equivalence with mutants and "other accepted results" need concrete return expressions."""
    if (not original.abstract and (original.list_bound is None or original.list_bound <= MUTATION_LIST_BOUND)
            and (not original.calls_inlined or original.max_inline <= MUTATION_INLINE_DEPTH)):
        return original
    plans = []
    if _has_lists(t):  # small lists first: quantifiers expand to finite formulas, so dozens of mutant proofs stay fast
        plans.append(dict(list_bound=MUTATION_LIST_BOUND, loop_bound=max(opts.loop_bound, MUTATION_LIST_BOUND)))
    if original.list_bound is None:
        plans.append(dict(loop_bound=opts.loop_bound))
    for cfg in plans:
        p = Prover(t.node, t.spec.pre, t.spec.post, use_invariants=False, use_contracts=False,
                   max_inline=MUTATION_INLINE_DEPTH, **_facts(t), **cfg)
        if p.analyse().status == "proved":
            return p
    return None


def _mutation_by_proof(t: Target, ref: Prover | None, rep: FunctionReport, opts: Options) -> None:
    """Score the contract by single-point edits. With no proved reference, edits are tested instead."""
    samples = None
    for desc, node in mutants(t.node):
        if ref is not None:
            p = Prover(node, t.spec.pre, t.spec.post, loop_bound=ref.loop_bound, use_invariants=False,
                       use_contracts=False, max_inline=ref.max_inline, **_facts(t),
                       list_bound=ref.list_bound, timeout_ms=ref.timeout_ms)
            r = p.analyse()
            if r.status in ("counterexample", "pre_unsat"):
                rep.killed += 1
                continue
        if ref is not None and r.status == "proved":
            if ref.outlasted_by(p):
                # On some input the original finishes within the bound and this edit does not:
                # almost always a loop that no longer terminates. Count it as caught.
                rep.killed += 1
                continue
            same = ref.equivalent_to(p)
            if same:
                rep.equivalent += 1
            else:
                rep.survived += 1
                rep.survivors.append(desc)
            continue
        # the mutant left the provable subset (or Z3 timed out): test it against the original
        if samples is None:
            fn, globs = compile_function(t.node, t.module)
            samples = fuzz.run(fn, t.spec.pre, t.spec.post, globs, opts.mutant_examples).samples
        _mutant_by_testing(t, desc, node, rep, opts, samples)


def _mutant_by_testing(t: Target, desc, node, rep: FunctionReport, opts: Options, samples) -> None:
    mfn, globs = compile_function(node, t.module)
    r = fuzz.run(mfn, t.spec.pre, t.spec.post, globs, opts.mutant_examples)
    if r.status in ("counterexample", "pre_unsat"):
        rep.killed += 1
        return
    if r.status != "passed":
        return
    # It passed the contract. Is it actually different from the original?
    differs = False
    for inputs, real in samples or []:
        try:
            differs = mfn(**copy.deepcopy(inputs)) != real
        except Exception:
            differs = True
        if differs:
            break
    if differs:
        rep.survived += 1
        rep.survivors.append(desc)
    else:
        rep.equivalent += 1


def check_function(t: Target, opts: Options) -> FunctionReport:
    rep = FunctionReport(str(t.path), t.name, t.line, PROVED)
    spec = t.spec
    if spec.errors:
        rep.verdict, rep.detail = SPEC_ERROR, "; ".join(spec.errors)
        return rep
    if not spec.post:
        rep.verdict = NO_SPEC
        rep.detail = "no postcondition in the docstring" if spec.pre else "no pre:/post: contract in the docstring"
        return rep
    t.using = _usable(t, rep)
    _synthesize(t, opts, rep)  # loops with no annotation: find invariants for them first

    prover, pr = _prove(t, opts, rep)
    if pr.status == "proved" and prover.unproved_termination:
        prover, pr = _infer_loop_measures(t, opts, rep, prover, pr)

    if pr.status == "pre_unsat":
        rep.verdict, rep.method = VACUOUS, "Z3 proof"
        rep.detail = "the preconditions contradict each other, so the contract can never fail"
        return rep
    if pr.status == "counterexample":
        rep.verdict, rep.method, rep.detail, rep.counterexample = COUNTEREXAMPLE, "Z3 proof", pr.detail, pr.counterexample
        return rep
    if pr.status == "proved":
        method = "Z3" + (" + invariants" if prover.havoc_names else "") + (" + induction" if prover.recursion_by_induction else "")
        if prover.list_bound is not None:
            method += f", lists <= {prover.list_bound}"
        elif prover.cutoffs:
            method += f", loops <= {prover.loop_bound}"
        elif prover.deep_calls:
            method += f", calls <= {prover.max_inline} deep"
        rep.method = method if method != "Z3" else "Z3 proof"
        rep.contract_proved = not prover.bounded
        rep.relied_on = sorted((prover.used_group | prover.calls_by_contract) - {t.name})
        if prover.calls_by_contract:
            rep.notes.append("relied on the proved contract of " + ", ".join(f"`{n}`" for n in sorted(prover.calls_by_contract)))
        if prover.calls_inlined:
            rep.notes.append("inlined " + ", ".join(f"`{n}`" for n in sorted(prover.calls_inlined)))
        if t.measure and prover.recursion_by_induction:
            rep.notes.append(f"inferred the measure `{t.measure}`; add `decreases: {t.measure}` to the "
                             f"docstring to make it explicit")
        if t.name in prover.calls_inlined and prover.deep_calls and not t.spec.decreases:
            tried = f" (no measure found among {', '.join(t.measure_tried)})" if t.measure_tried else ""
            rep.notes.append(f"recursion is checked only a few calls deep{tried}; add a `decreases:` line to the "
                             f"docstring to prove it for every input")
        if prover.post_is_tautology():
            rep.verdict = VACUOUS
            rep.detail = "the postcondition holds for any return value; it checks nothing about the code"
            return rep
        rep.detail = pr.detail
        if prover.list_bound is not None and prover.cutoffs:
            rep.notes.append(f"a loop can run more than {prover.loop_bound} times on lists of at most "
                             f"{prover.list_bound} items; check that it terminates")
        if prover.abstract and prover.unproved_termination:
            lines = ", ".join(str(n) for n in sorted(prover.unproved_termination))
            rep.notes.append(f"termination of the while loop on line {lines} is not proved; "
                             f"add a `# decreases:` comment to prove it")
        ref = _reference(t, prover, opts)
        other = ref.other_accepted_result() if ref else None
        if other:
            rep.notes.append(
                f"contract also accepts {other['also_accepted']!r} where the code returns "
                f"{other['returned']!r}, for inputs {other['inputs']}")
        _mutation_by_proof(t, ref, rep, opts)
        rep.verdict = BOUNDED if prover.bounded else PROVED
    else:
        rep.notes.append(f"outside the prover's subset ({pr.detail}); used property testing")
        rep.method = "property testing"
        fn, globs = compile_function(t.node, t.module)
        fr = fuzz.run(fn, spec.pre, spec.post, globs, opts.examples)
        if fr.status == "pre_unsat":
            rep.verdict, rep.detail = VACUOUS, fr.detail + "; the contract is almost never exercised"
            return rep
        if fr.status == "counterexample":
            rep.verdict, rep.detail, rep.counterexample = COUNTEREXAMPLE, fr.detail, fr.counterexample
            return rep
        if fr.status != "passed":
            rep.verdict, rep.detail = (ERROR if fr.status == "error" else NO_SPEC), fr.detail
            return rep
        accepted, total = fuzz.accepts_wrong_results(spec.post, globs, fr.samples)
        if total and accepted == total:
            rep.verdict = VACUOUS
            rep.detail = f"the postcondition accepted all {total} wrong results it was offered"
            return rep
        rep.detail = fr.detail
        for desc, node in mutants(t.node):
            _mutant_by_testing(t, desc, node, rep, opts, fr.samples)
        rep.verdict = TESTED

    scored = rep.killed + rep.survived
    rep.strength = round(rep.killed / scored, 2) if scored else None
    if rep.strength is not None and rep.strength < opts.min_strength:
        rep.verdict = WEAK
        if rep.detail:  # keep what was proved (or tested), which the WEAK message replaces
            rep.notes.insert(0, f"{rep.method}: {rep.detail}")
        rep.detail = (f"{rep.survived} of {scored} behaviour-changing edits still pass the contract "
                      f"(strength {rep.strength:.2f} < {opts.min_strength:.2f})")
    return rep


@dataclass
class _Callee:
    node: ast.FunctionDef
    spec: object
    loops: dict
    proved: bool  # contract proved for every valid input: callers may use it instead of the body
    measure: str | None = None  # written or inferred `decreases:` measure


def _loops_without_lemmas(t: Target) -> dict:
    """The function's loop annotations before its `# using:` lines are checked (dropped)."""
    return {line: dataclasses.replace(spec, using=[]) for line, spec in t.spec.loops.items()}


def _callees_first(functions: list[Target]) -> list[Target]:
    """Order functions so that each comes after the functions it calls (cycles: any order)."""
    by_name = {t.name: t for t in functions}
    out, state = [], {}

    def visit(t):
        if state.get(t.name):
            return
        state[t.name] = "visiting"
        for node in ast.walk(t.node):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in by_name:
                visit(by_name[node.func.id])
        state[t.name] = "done"
        out.append(t)

    for t in functions:
        visit(t)
    return out


def _measure(t: Target) -> str | None:
    """The function's `decreases:` measure: written, or else inferred."""
    return t.spec.decreases or t.measure


def _calls_itself(t: Target) -> bool:
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == t.name
               for n in ast.walk(t.node))


_MEASURABLE = {"int", "bool", "list[int]"}  # parameter types a measure part can be made of


def _gap_measures(tests: list[ast.AST], allowed: set[str] | None = None) -> list[str]:
    """Candidate measures from comparisons: the gap a loop or recursion closes. For `a < b`,
    `a <= b`, `a > b`, `a >= b` and `a != b`, both `b - a` and `a - b` (`lo <= hi` gives
    `hi - lo`, `i < len(xs)` gives `len(xs) - i`). With `allowed`, only candidates whose names
    are all in it (a recursive measure is evaluated on the parameters)."""
    out: list[str] = []
    for test in tests:
        for node in ast.walk(test):
            if not isinstance(node, ast.Compare):
                continue
            left = node.left
            for op, right in zip(node.ops, node.comparators):
                if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.NotEq)) and not (
                        isinstance(left, ast.Constant) and isinstance(right, ast.Constant)):
                    for big, small in ((right, left), (left, right)):
                        if isinstance(small, ast.Constant) and small.value == 0:
                            gap = big
                        elif isinstance(big, ast.Constant) and big.value == 0:
                            gap = ast.UnaryOp(ast.USub(), small)
                        else:
                            gap = ast.BinOp(big, ast.Sub(), small)
                        src = ast.unparse(gap)
                        names = {n.id for n in ast.walk(gap) if isinstance(n, ast.Name)}
                        if src not in out and (allowed is None or names <= allowed) and names:
                            out.append(src)
                left = right
    return out


def _measure_candidates(members: list[Target]) -> list[dict[str, str]]:
    """Measures to try for a call cycle with none written, one dict (name -> measure) per guess:
    the k-th parameter of every member, for each k; for direct recursion, the gaps closed by the
    function's comparisons (`hi - lo`); then every parameter in order as a lexicographic tuple
    (Dafny's default), when the members take the same number of them."""
    params = {t.name: [a.arg for a in t.node.args.args
                       if a.annotation is not None and ast.unparse(a.annotation) in _MEASURABLE]
              for t in members}
    out = []
    for k in range(min(len(p) for p in params.values())):
        out.append({name: p[k] for name, p in params.items()})
    if len(members) == 1:
        t = members[0]
        allowed = {a.arg for a in t.node.args.args} | {"len"}
        seen = {c[t.name] for c in out}
        out += [{t.name: g} for g in _gap_measures(t.node.body, allowed) if g not in seen]
    if len({len(p) for p in params.values()}) == 1 and len(next(iter(params.values()))) > 1:
        out.append({name: ", ".join(p) for name, p in params.items()})
    return out


MAX_CANDIDATES = 60     # guessed invariants per loop
MAX_HOUDINI_ROUNDS = 12  # each round drops every candidate that failed


def _invariant_candidates(t: Target, line: int) -> list[str]:
    """Guessed invariants for the loop on `line` (Houdini candidates): each changed variable is
    non-negative; each changed variable is at most / at least (one more than) a parameter or an
    earlier variable; and the same bounds between the two sides of the loop's comparisons
    (`while k != n` gives `k <= n`). Wrong guesses are harmless: each is checked like a written
    invariant, and those that fail are dropped."""
    loop = next((n for n in ast.walk(t.node) if isinstance(n, (ast.For, ast.While)) and n.lineno == line), None)
    if loop is None:
        return []
    changed = sorted(Prover._modified(loop.body))
    earlier = [a.arg for a in t.node.args.args]
    for node in ast.walk(t.node):
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and node.lineno < line:
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                for name in ast.walk(target):
                    if isinstance(name, ast.Name) and name.id not in earlier:
                        earlier.append(name.id)
    pairs = [(v, w) for v in changed for w in earlier + changed if w != v]
    if isinstance(loop, ast.While):
        for node in ast.walk(loop.test):
            if isinstance(node, ast.Compare):
                left = node.left
                for right in node.comparators:
                    pairs.append((ast.unparse(left), ast.unparse(right)))
                    left = right
    out = [f"{v} >= 0" for v in changed]
    lists = [a.arg for a in t.node.args.args
             if a.annotation is not None and ast.unparse(a.annotation) == "list[int]"]
    for v in changed:  # positions in a list: at most its length, or below it
        for xs in lists:
            if v != xs:
                out += [f"{v} <= len({xs})", f"{v} < len({xs})"]
    for a, b in pairs:
        a_, b_ = (_paren(x) for x in (a, b))  # parentheses only around compound expressions
        out += [f"{a_} <= {b_}", f"{b_} <= {a_}", f"{a_} <= {b_} + 1", f"{b_} <= {a_} + 1"]
    written = set(t.loops[line].invariants) if line in t.loops else set()
    seen, unique = set(), []
    for c in out:
        if c not in seen and c not in written:
            seen.add(c)
            unique.append(c)
    return unique[:MAX_CANDIDATES]


def _strengthen(t: Target, opts: Options, cfg: dict, goal) -> tuple | None:
    """Houdini: add guessed invariants to every loop that has written ones, drop the guesses that
    are not inductive, and repeat until none fails. What survives was proved inductive together
    with the written invariants, so the proof that uses it is sound. Returns
    (prover, result, {line: kept guesses}) when the proof then meets `goal`, else None (and
    leaves the loops as they were). Kept guesses are pruned to a small set for the report."""
    base = dict(t.loops)
    lines = [line for line, spec in base.items() if spec.inductive]
    if not lines:
        return None
    return _houdini(t, cfg, goal, {line: base[line] for line in lines},
                    {line: _invariant_candidates(t, line) for line in lines})


def _houdini(t: Target, cfg: dict, goal, specs: dict, guesses: dict) -> tuple | None:
    """The Houdini algorithm. Give each loop in `specs` its guesses as candidate invariants,
    prove, drop every guess that failed its checks, and repeat until none fails. Survivors were
    proved inductive together with the written invariants, so a proof using them is sound. When
    the proof meets `goal`, the guesses are pruned to the ones it needs, `t.loops` is left
    holding them, and (prover, result, {line: kept guesses}) is returned; otherwise None, with
    `t.loops` as it was."""
    base = dict(t.loops)
    guesses = {line: list(g) for line, g in guesses.items()}

    def attempt(chosen):
        t.loops = {**base, **{line: dataclasses.replace(spec, candidates=list(chosen[line]))
                              for line, spec in specs.items()}}
        prover = Prover(t.node, t.spec.pre, t.spec.post, **_facts(t), **cfg)
        return prover, prover.analyse()

    for _ in range(MAX_HOUDINI_ROUNDS):
        prover, result = attempt(guesses)
        if result.status != "candidates_failed":
            break
        for line, src in result.dropped:
            if src in guesses.get(line, []):
                guesses[line].remove(src)
    if not goal(prover, result):
        t.loops = base
        return None
    # Keep only the guesses the proof needs, so the note suggests a short, useful invariant.
    for line in specs:
        for src in list(guesses[line]):
            trial = {**guesses, line: [g for g in guesses[line] if g != src]}
            p2, r2 = attempt(trial)
            if goal(p2, r2):
                guesses, prover, result = trial, p2, r2
    attempt(guesses)  # leave t.loops holding the kept guesses
    return prover, result, {line: g for line, g in guesses.items() if g}


def _replace_name(node: ast.AST, name: str, by: ast.expr) -> ast.expr:
    """A copy of `node` with every `name` replaced by the expression `by`."""
    class Swap(ast.NodeTransformer):
        def visit_Name(self, n):
            return copy.deepcopy(by) if n.id == name else n
    return Swap().visit(copy.deepcopy(node))


def _initial_values(t: Target, line: int) -> dict[str, str]:
    """Each variable's last simple assignment before the loop on `line` (`v = expr`, or
    `a, b = x, y`): the value it enters the loop with, if no other assignment intervenes."""
    out: dict[str, str] = {}
    for node in sorted((n for n in ast.walk(t.node) if isinstance(n, ast.Assign) and n.lineno < line),
                       key=lambda n: n.lineno):
        target, value = node.targets[0], node.value
        if isinstance(target, ast.Name):
            out[target.id] = ast.unparse(value)
        elif isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple) and len(target.elts) == len(value.elts):
            for tt, vv in zip(target.elts, value.elts):
                if isinstance(tt, ast.Name):
                    out[tt.id] = ast.unparse(vv)
    return out


def _paren(src: str) -> str:
    """Parentheses around a compound expression only (`a`, `len(xs)`, `0` stay bare)."""
    simple = (ast.Name, ast.Constant, ast.Call, ast.Subscript)
    return src if isinstance(ast.parse(src, mode="eval").body, simple) else f"({src})"


def _plus(init: str | None, term: str) -> str:
    if init in (None, "0"):
        return term
    return f"{init} + {term}"


def _body_templates(body: list[ast.stmt], x: str, item_at, done: str, j_range: str, init: dict) -> list[str]:
    """Invariant guesses from one loop body. `x` is the loop variable: an item of the list
    `item_at`, or (item_at None) an index. `done` counts finished iterations; `j_range` ranges
    over them (as indices). Shared by `for` loops and `while` loops with a counter."""
    out: list[str] = []
    j = ast.Name("j", ast.Load())

    def at_j(e):  # the expression as it was in iteration j
        item = ast.Subscript(copy.deepcopy(item_at), copy.deepcopy(j), ast.Load()) if item_at is not None else j
        return ast.unparse(_replace_name(e, x, item))

    def as_item(e):
        """The list this expression is the current item of, when it is (`x` itself in a loop over
        a list; `seq[x]` in an index loop counted from 0), else None."""
        if item_at is not None and isinstance(e, ast.Name) and e.id == x:
            return ast.unparse(item_at)
        if (item_at is None and done == x and isinstance(e, ast.Subscript) and isinstance(e.slice, ast.Name)
                and e.slice.id == x and isinstance(e.value, ast.Name)):
            return e.value.id
        return None

    for stmt in body:  # statements directly in the body
        if isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, ast.Add) and isinstance(stmt.target, ast.Name):
            v, e = stmt.target.id, stmt.value
            if (seq := as_item(e)) is not None:  # a running total
                out.append(f"{v} == {_plus(init.get(v), f'sum({seq}[:{done}])')}")
            elif isinstance(e, ast.Constant) and isinstance(e.value, int):
                out.append(f"{v} == {_plus(init.get(v), done if e.value == 1 else f'{e.value} * {done}')}")
        if (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute) and stmt.value.func.attr == "append"
                and isinstance(stmt.value.func.value, ast.Name) and len(stmt.value.args) == 1
                and init.get(stmt.value.func.value.id) == "[]"):
            v = stmt.value.func.value.id
            out.append(f"len({v}) == {done}")
            out.append(f"all({v}[j] == {at_j(stmt.value.args[0])} for j in {j_range})")
        if not isinstance(stmt, ast.If):
            continue
        if any(isinstance(s, (ast.Return, ast.Break)) for s in stmt.body):  # a search that stops early
            out.append(f"all(not ({at_j(stmt.test)}) for j in {j_range})")
        test = stmt.test
        if (len(stmt.body) == 1 and isinstance(stmt.body[0], ast.Assign) and not stmt.orelse
                and isinstance(stmt.body[0].targets[0], ast.Name) and isinstance(test, ast.Compare)
                and len(test.ops) == 1 and isinstance(test.ops[0], (ast.Gt, ast.Lt, ast.GtE, ast.LtE))):
            # A running maximum or minimum: `if x > best: best = x` (or `best < x`, or `<` for min).
            v, new = stmt.body[0].targets[0].id, stmt.body[0].value
            left, right = test.left, test.comparators[0]
            seq = as_item(new)
            if seq is not None and {ast.unparse(left), ast.unparse(right)} == {ast.unparse(new), v}:
                bigger = isinstance(test.ops[0], (ast.Gt, ast.GtE)) == (ast.unparse(left) == ast.unparse(new))
                kind = "max" if bigger else "min"
                out.append(f"{done} == 0 or {v} == {kind}({seq}[:{done}])")
                if init.get(v) is not None:
                    out.append(f"{done} > 0 or {v} == {init[v]}")
        for s in stmt.body:  # a count of items that meet a condition
            if (isinstance(s, ast.AugAssign) and isinstance(s.op, ast.Add) and isinstance(s.target, ast.Name)
                    and isinstance(s.value, ast.Constant) and s.value.value == 1):
                v = s.target.id
                out += [f"{v} <= {_plus(init.get(v), done)}", f"{v} >= {init.get(v) or 0}"]
    return out


def _search_templates(loop: ast.While) -> list[str]:
    """A search that narrows a range: `if seq[mid] == t: return mid`, with `lo = mid + 1` and
    `hi = mid - 1` elsewhere. Guess that `t` is not left of `lo`, nor right of `hi`."""
    out: list[str] = []
    for node in ast.walk(loop):
        if not (isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq)
                and isinstance(node.left, ast.Subscript) and isinstance(node.left.slice, ast.Name)):
            continue
        seq, idx, t = ast.unparse(node.left.value), node.left.slice.id, ast.unparse(node.comparators[0])
        for assign in ast.walk(loop):
            if (isinstance(assign, ast.Assign) and isinstance(assign.targets[0], ast.Name)
                    and isinstance(assign.value, ast.BinOp) and isinstance(assign.value.left, ast.Name)
                    and assign.value.left.id == idx and isinstance(assign.value.right, ast.Constant)
                    and assign.value.right.value == 1):
                v = assign.targets[0].id
                if isinstance(assign.value.op, ast.Add):
                    out.append(f"all({seq}[j] != {t} for j in range({v}))")
                elif isinstance(assign.value.op, ast.Sub):
                    out.append(f"all({seq}[j] != {t} for j in range({v} + 1, len({seq})))")
    return out


def _synthesis_candidates(t: Target, line: int) -> list[str]:
    """Invariant guesses read off the loop's code, for loops with no annotation. See
    `_body_templates` (running totals and counts, built lists, early exits, running maximum and
    minimum, conditional counts) and `_search_templates`; in a while loop, also `a += c` with
    `b -= c` -> `a + b` is unchanged. A while loop with a counter (`i = 0 ... i += 1`) gets the
    body templates too, with `i` as its index."""
    loop = next((n for n in ast.walk(t.node) if isinstance(n, (ast.For, ast.While)) and n.lineno == line), None)
    if loop is None:
        return []
    init = _initial_values(t, line)
    out: list[str] = []
    if isinstance(loop, ast.For) and isinstance(loop.target, ast.Name):
        x, it = loop.target.id, loop.iter
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range" and it.args:
            start = ast.unparse(it.args[0]) if len(it.args) > 1 else "0"
            done = x if start == "0" else f"({x} - {start})"     # iterations finished so far
            j_range = f"range({start}, {x})" if start != "0" else f"range({x})"
            out += _body_templates(loop.body, x, None, done, j_range, init)
        else:
            out += _body_templates(loop.body, x, it, "_index", "range(_index)", init)
    if isinstance(loop, ast.While):
        steps = {}  # variable -> constant added per iteration (unconditional, top level of the body)
        for stmt in loop.body:
            if (isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name)
                    and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, int)
                    and isinstance(stmt.op, (ast.Add, ast.Sub))):
                steps[stmt.target.id] = stmt.value.value * (1 if isinstance(stmt.op, ast.Add) else -1)
        names = sorted(steps)
        for a in names:
            for b in names:
                if a < b and init.get(a) is not None and init.get(b) is not None:
                    if steps[a] == -steps[b]:
                        out.append(f"{a} + {b} == {_paren(init[a])} + {_paren(init[b])}")
                    elif steps[a] == steps[b]:
                        out.append(f"{a} - {b} == {_paren(init[a])} - {_paren(init[b])}")
        for c, step in steps.items():  # a counter: treat the loop like `for c in range(init, ...)`
            if step == 1 and init.get(c) is not None:
                start = init[c]
                done = c if start == "0" else f"({c} - {_paren(start)})"
                j_range = f"range({c})" if start == "0" else f"range({start}, {c})"
                out += _body_templates([s for s in loop.body if not (isinstance(s, ast.AugAssign)
                                                                       and isinstance(s.target, ast.Name)
                                                                       and s.target.id == c)],
                                       c, None, done, j_range, init)
        out += _search_templates(loop)
    return out


def _synthesize(t: Target, opts: Options, rep: FunctionReport) -> None:
    """Loops with no annotation: find invariants from scratch (templates read off the code, plus
    the strengthening guesses), with Houdini. On success they become the loops' invariants, so
    the rest of the check (measure inference, strengthening) treats them as if written."""
    lines = sorted(n.lineno for n in ast.walk(t.node) if isinstance(n, (ast.For, ast.While))
                   and not (t.loops.get(n.lineno) and t.loops[n.lineno].inductive))
    if not lines:
        return
    specs = {line: dataclasses.replace(t.loops.get(line) or LoopSpec(), synthesized=True) for line in lines}
    guesses = {}
    for line in lines:
        seen, guesses[line] = set(), []
        for g in _synthesis_candidates(t, line) + _invariant_candidates(t, line):
            if g not in seen:
                seen.add(g)
                guesses[line].append(g)
    found = _houdini(t, dict(use_invariants=True, loop_bound=opts.loop_bound),
                     lambda p, r: r.status == "proved", specs, guesses)
    if not found:
        return
    _, _, kept = found
    for line in lines:  # promote the survivors: from here on they act as written invariants
        t.loops[line] = dataclasses.replace(specs[line], invariants=kept.get(line, []), candidates=[])
    parts = [f"{', '.join(f'`{g}`' for g in gs)} (line {line})" for line, gs in sorted(kept.items())]
    rep.notes.append("synthesized loop invariants " + ("; ".join(parts) if parts else "(none needed)")
                     + ", proved automatically; add them as `# invariant:` lines to make them explicit")


def _strengthened_note(kept: dict) -> str:
    parts = [f"{', '.join(f'`{g}`' for g in gs)} (line {line})" for line, gs in sorted(kept.items())]
    return ("strengthened the loop invariants with " + "; ".join(parts)
            + ", proved invariant automatically; add them as `# invariant:` lines to make them explicit")


def _infer_loop_measures(t: Target, opts: Options, rep: FunctionReport, prover: Prover, pr: ProofResult):
    """For while loops proved by invariant but with no `# decreases:`, try the gaps their
    conditions close. A candidate is kept when the proof still goes through with that loop's
    termination proved too; it is checked exactly like a written one."""
    for line in sorted(prover.unproved_termination):
        loop = next((n for n in ast.walk(t.node) if isinstance(n, ast.While) and n.lineno == line), None)
        spec = t.loops.get(line)
        if loop is None or spec is None:
            continue
        tried = []

        def terminates(p, r, line=line):
            return r.status == "proved" and p.havoc_names and line not in p.unproved_termination

        for gap in _gap_measures([loop.test]):
            t.loops[line] = dataclasses.replace(spec, decreases=gap)
            probe = FunctionReport(str(t.path), t.name, t.line, PROVED)
            p2, r2 = _prove(t, opts, probe)
            if terminates(p2, r2):  # `_prove` strengthens the invariants itself if the measure needs it
                prover, pr = p2, r2
                rep.notes.append(f"inferred the measure `{gap}` for the loop on line {line}; add "
                                 f"`# decreases: {gap}` above it to make it explicit")
                rep.notes += [n for n in probe.notes if n.startswith("strengthened")]
                break
            tried.append(f"`{gap}`")
        else:
            t.loops[line] = spec
            if tried:
                rep.notes.append(f"no measure found for the loop on line {line} (tried {', '.join(tried)})")
    return prover, pr


def _infer_measures(members: list[Target], callees: dict, lemmas: dict, opts: Options) -> None:
    """Find a measure for a recursive call cycle that has none written. A candidate is kept only
    if every member's proof then goes through by induction (measure checks included); it is
    checked exactly like a written one, so a wrong guess can only fail, never mislead."""
    tried = []
    for candidate in _measure_candidates(members):
        for t in members:
            t.measure = candidate[t.name]
            callees[t.name].measure = candidate[t.name]
        ok = True
        for t in members:
            t.lemmas, t.callees = lemmas, callees
            t.group = {m.name for m in members}
            probe = FunctionReport(str(t.path), t.name, t.line, PROVED)
            t.using = _usable(t, probe)
            prover, result = _prove(t, opts, probe)
            if not (result.status == "proved" and prover.recursion_by_induction):
                ok = False
                break
        if ok:
            return
        tried.append(" / ".join(f"`{candidate[t.name]}`" for t in members) if len(members) > 1
                     else f"`{candidate[members[0].name]}`")
    for t in members:
        t.measure = None
        callees[t.name].measure = None
        t.measure_tried = tried


def _call_cycles(functions: list[Target]) -> dict[str, frozenset]:
    """Each function's strongly connected component of the call graph (Tarjan): the functions it
    can reach and be reached from. A function in no cycle gets just itself."""
    names = {t.name for t in functions}
    calls = {t.name: {n.func.id for n in ast.walk(t.node)
                      if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in names}
             for t in functions}
    index, low, stack, on_stack, out, counter = {}, {}, [], set(), {}, [0]

    def connect(v):
        index[v] = low[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        on_stack.add(v)
        for w in calls[v]:
            if w not in index:
                connect(w)
                low[v] = min(low[v], low[w])
            elif w in on_stack:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            component = set()
            while True:
                w = stack.pop()
                on_stack.discard(w)
                component.add(w)
                if w == v:
                    break
            for w in component:
                out[w] = frozenset(component)

    for t in functions:
        if t.name not in index:
            connect(t.name)
    return out


def _settle_cycle(members: list[Target], by_target: dict, run) -> None:
    """Mutually recursive proofs assume each other's contracts, so they stand or fall together:
    any member whose proof relied on a member whose contract was not proved is checked again
    without that reliance (its calls are then inlined, so it is bounded), until nothing changes."""
    names = {t.name for t in members}
    while True:
        failed = {t.name for t in members if not by_target[id(t)].contract_proved}
        redo = [t for t in members
                if by_target[id(t)].contract_proved and set(by_target[id(t)].relied_on) & failed & names]
        if not redo:
            return
        for t in redo:
            broken = sorted(set(by_target[id(t)].relied_on) & failed)
            t.group = {t.name} if t.spec.decreases else set()  # direct recursion still fine
            # Do not use the failed members' contracts at all (they are marked unproved already).
            rep = run(t)
            rep.notes.insert(0, "mutual recursion with " + ", ".join(f"`{n}`" for n in broken)
                             + " not used: their contracts are not proved")


def check_paths(paths: list[Path], opts: Options) -> list[FunctionReport]:
    reports = []
    for path in paths:
        try:
            targets = discover(path)
        except Exception as exc:
            reports.append(FunctionReport(str(path), "<module>", 1, ERROR, detail=f"could not load: {exc}"))
            continue
        # Lemmas first, in file order (a lemma may use the ones above it); then the functions,
        # callees before callers, so a caller knows which contracts are proved. Every function
        # sees all of the file's lemmas and functions. Reports keep the file's order.
        lemmas: dict[str, _Lemma] = {}
        functions = [t for t in targets if not t.spec.is_lemma]
        callees = {t.name: _Callee(t.node, t.spec, _loops_without_lemmas(t), False) for t in functions}
        by_target: dict[int, FunctionReport] = {}

        def run(t):
            t.lemmas, t.callees = lemmas, callees
            try:
                rep = check_lemma(t, opts) if t.spec.is_lemma else check_function(t, opts)
            except Exception as exc:  # keep the gate running; report the crash
                rep = FunctionReport(str(path), t.name, t.line, ERROR,
                                     detail=f"checker crashed: {type(exc).__name__}: {exc}")
            if t.spec.is_lemma:
                lemmas[t.name] = _Lemma(t.node, t.spec, rep.verdict == PROVED)
            else:
                callees[t.name] = _Callee(t.node, t.spec, t.loops or _loops_without_lemmas(t), rep.contract_proved,
                                          _measure(t))
            by_target[id(t)] = rep
            return rep

        for t in targets:
            if t.spec.is_lemma:
                run(t)
        cycle_of = _call_cycles(functions)
        by_name = {t.name: t for t in functions}
        unchecked = {name: len(cycle) for name, cycle in cycle_of.items()}
        recursive = {t.name for t in functions if len(cycle_of[t.name]) > 1 or _calls_itself(t)}
        inferred: dict = {}
        for t in _callees_first(functions):
            cycle = cycle_of[t.name]
            # Members of t's call cycle that have a measure may serve as induction hypotheses.
            if t.name in recursive and not inferred.get(cycle) and not any(by_name[n].spec.decreases for n in cycle):
                inferred[cycle] = True
                _infer_measures([by_name[n] for n in sorted(cycle)], callees, lemmas, opts)
            t.group = {n for n in cycle if _measure(by_name[n])} if _measure(t) else set()
            run(t)
            for n in cycle:
                unchecked[n] -= 1
            if unchecked[t.name] == 0 and len(cycle) > 1:
                _settle_cycle([by_name[n] for n in sorted(cycle)], by_target, run)
        reports += [by_target[id(t)] for t in targets]
    return reports
