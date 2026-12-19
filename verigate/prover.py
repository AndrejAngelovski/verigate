"""Symbolic execution of a Python subset into Z3.

Values: `int`, `bool` and `list[int]`. A list is a Z3 integer array plus a length (`ZList`): items
past the length are unconstrained. Arrays, unlike Z3's sequence theory, work well with quantified
facts such as sortedness, which loop invariants over lists usually need.
Statements: assignment (including `a, b = x, y` and `xs[i] = v` on local lists), `+=`, `.append`
on local lists, `if`/`elif`/`else`, `for` over a list or `range(...)`, `while`, `break`,
`continue`, `return`, `raise`, `assert`.
Expressions: integer arithmetic with Python's floor-division and modulo semantics, comparisons,
`and`/`or`/`not`, conditional expressions, `abs`, `min`/`max` of numbers, and for lists:
indexing (negative too), slicing, `+`, `==`, `in`, `len`, `sum`, `min`, `max`, list literals, and
`all(...)` / `any(...)` over generators (written as quantifiers, mainly for contracts).

Loops annotated with `# invariant:` (and optionally `# decreases:`) comments are proved inductively
for every iteration count; see `_inductive`. Other loops are unrolled up to `loop_bound`
iterations. Executions that would need more are cut off and recorded, so a result is either a full
proof (no cut-offs reachable) or a bounded proof: correct for every input whose loops run at most
`loop_bound` times. Counterexamples are always real executions.

Lemmas (`prove_lemma`) are proved directly or by induction on list lengths or int parameters;
a function's `using:` lines add instances of proved lemmas to what its proof may assume.
"""
from __future__ import annotations

import ast
import builtins
import itertools
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import z3

MAX_PATHS = 1024
MAX_STEPS = 50_000
MAX_INLINE = 4  # call nesting the prover follows; deeper calls (recursion) are cut off

INT = z3.IntSort()
BOOL = z3.BoolSort()
ARR = z3.ArraySort(z3.IntSort(), z3.IntSort())
# Value kinds, as plain strings (Z3 sorts compare badly with anything that is not a sort).
K_INT, K_BOOL, LIST = "int", "bool", "list[int]"
_PARAMS = "\0params"  # env key: list parameters still bound to the caller's object

_fresh = itertools.count()


class Unsupported(Exception):
    """The function or its contract uses something outside the supported subset."""


@dataclass
class ProofResult:
    status: str  # proved | counterexample | pre_unsat | unsupported | unknown | invariant_failed | candidates_failed
    detail: str = ""
    counterexample: dict | None = None
    dropped: list | None = None  # candidates_failed: (loop line, candidate) pairs that are not invariant


@dataclass
class _Loop:
    brk: object
    cont: object


# ---------- lists ----------
class ZList:
    """A list[int] as a Z3 array plus a length. `items` is set for list literals, so appending a
    literal can be a plain Store instead of a lambda.

    A slice also remembers the array it reads from (`base`) and where (`off`): item i is
    base[i + off]. Items and quantifiers over a slice are written on the base array's own indices
    (`x in xs[1:]` becomes "some j in [1, len(xs)) has xs[j] == x"), because Z3 matches
    quantifier instances syntactically and never connects xs[q + 1] with xs[j] by arithmetic."""
    __slots__ = ("arr", "n", "items", "base", "off")

    def __init__(self, arr, n, items=None, base=None, off=None):
        self.arr, self.n, self.items, self.base, self.off = arr, n, items, base, off

    def at(self, i):
        if self.base is not None:
            return z3.Select(self.base, i + self.off)
        return z3.Select(self.arr, i)

    def span(self):
        """(array, first index) such that the items are array[first : first + n]."""
        if self.base is not None:
            return self.base, self.off
        return self.arr, z3.IntVal(0)

    def exprs(self):
        return (self.arr, self.n)


def _is_list(e) -> bool:
    return isinstance(e, ZList)


def _list(e, what: str) -> ZList:
    if not _is_list(e):
        raise Unsupported(f"{what} is not a list of ints")
    return e


def _int(e):
    if _is_list(e):
        raise Unsupported("a number was expected, got a list")
    if z3.is_bool(e):
        return z3.If(e, z3.IntVal(1), z3.IntVal(0))
    if z3.is_int(e):
        return e
    raise Unsupported(f"a number was expected, got a {e.sort()}")


def _bool(e):
    if _is_list(e):
        return e.n > 0
    if z3.is_bool(e):
        return e
    if z3.is_int(e):
        return e != 0
    raise Unsupported(f"a condition was expected, got a {e.sort()}")


def _list_of(values) -> ZList:
    items = [_int(v) for v in values]
    arr = z3.K(INT, z3.IntVal(0))
    for i, v in enumerate(items):
        arr = z3.Store(arr, i, v)
    return ZList(arr, z3.IntVal(len(items)), items)


# One bound-variable name for every list lambda: Z3 treats lambdas that differ only in that name
# as different terms, so `xs[1:]` built twice would not be recognised as the same list (that made
# induction over list tails undecidable). Nesting is safe: an inner lambda is already closed.
_LAMBDA_VAR = z3.Int("__k")


def _concat(a: ZList, b: ZList) -> ZList:
    if b.items is not None:  # xs + [v, ...]: plain stores
        arr = a.arr
        for j, v in enumerate(b.items):
            arr = z3.Store(arr, a.n + j, v)
        items = a.items + b.items if a.items is not None else None
        return ZList(arr, a.n + len(b.items), items)
    k = _LAMBDA_VAR
    return ZList(z3.Lambda([k], z3.If(k < a.n, a.at(k), b.at(k - a.n))), a.n + b.n)


def _slice(a: ZList, lo, hi, offset=None) -> ZList:
    """a[lo:hi] with lo, hi already clamped to [0, len]. `offset` is where item 0 of the slice
    is read from; it only matters when the slice is not empty, so it may skip the clamp to the
    length. That keeps `xs[1:]` the same term whatever the length, which induction relies on."""
    n = z3.If(hi > lo, hi - lo, 0)
    offset = lo if offset is None else offset
    off_s = z3.simplify(offset)
    if z3.is_int_value(off_s) and off_s.as_long() == 0:  # a prefix keeps the same array
        return ZList(a.arr, n, base=a.base, off=a.off)
    k = _LAMBDA_VAR
    base, first = a.span()
    return ZList(z3.Lambda([k], a.at(k + off_s)), n, base=base, off=z3.simplify(first + off_s))


def _ite(c, a, b):
    if _is_list(a) or _is_list(b):
        a, b = _list(a, "a branch"), _list(b, "a branch")
        return ZList(z3.If(c, a.arr, b.arr), z3.If(c, a.n, b.n))
    a, b = _same_sort(a, b)
    return z3.If(c, a, b)


def _value_exprs(v) -> tuple:
    return v.exprs() if _is_list(v) else (v,)


def py_floordiv(a, b):
    # SMT-LIB `div` floors when the divisor is positive; flip signs to match Python otherwise.
    return z3.If(b > 0, a / b, (-a) / (-b))


def py_mod(a, b):
    return a - b * py_floordiv(a, b)


def _same_sort(a, b):
    if _is_list(a) or _is_list(b):
        return a, b
    if z3.is_bool(a) != z3.is_bool(b):
        return _int(a), _int(b)
    return a, b


_REC: dict = {}


def _rec(name: str):
    """sum / max / min of the first n items of an array, as recursive functions Z3 unfolds as
    needed. They recurse from the end: f(a, k+1) unfolds to f(a, k) and a[k], the step a prefix
    invariant like `total == sum(xs[:_index])` needs."""
    if name not in _REC:
        a, n = z3.Array(f"__{name}_a", INT, INT), z3.Int(f"__{name}_n")
        f = z3.RecFunction(f"py_{name}", ARR, INT, INT)
        last, prev = z3.Select(a, n - 1), f(a, n - 1)
        if name == "sum":
            body = z3.If(n <= 0, 0, prev + last)
        elif name == "max":
            body = z3.If(n <= 1, z3.Select(a, 0), z3.If(last >= prev, last, prev))
        else:
            body = z3.If(n <= 1, z3.Select(a, 0), z3.If(last <= prev, last, prev))
        z3.RecAddDefinition(f, [a, n], body)
        _REC[name] = f
    return _REC[name]


def _sort_of(annotation: ast.expr | None, what: str):
    if isinstance(annotation, ast.Name) and annotation.id == "int":
        return K_INT
    if isinstance(annotation, ast.Name) and annotation.id == "bool":
        return K_BOOL
    if (isinstance(annotation, ast.Subscript) and isinstance(annotation.value, ast.Name)
            and annotation.value.id == "list" and isinstance(annotation.slice, ast.Name)
            and annotation.slice.id == "int"):
        return LIST
    shown = ast.unparse(annotation) if annotation is not None else "no annotation"
    raise Unsupported(f"{what} is `{shown}`; the prover handles int, bool and list[int]")


def _kind(v):
    if _is_list(v):
        return LIST
    return K_BOOL if z3.is_bool(v) else K_INT


def _fresh_value(kind, name: str):
    """A fresh unknown of the given kind, plus the facts every such value satisfies."""
    if kind == LIST:
        lst = ZList(z3.Array(name, INT, INT), z3.Int(f"len({name})"))
        return lst, [lst.n >= 0]
    return z3.Const(name, INT if kind == K_INT else BOOL), []


def _portfolio(facts, budget_ms: int, seeds) -> tuple:
    """Run one solver per seed in parallel, each in its own Z3 context (contexts are not shared
    between threads; translate() carries recursive definitions along). The first decisive answer
    wins and the others are interrupted. Returns (result, model in the main context or None)."""
    jobs = []
    for seed in seeds:
        ctx = z3.Context()
        jobs.append((ctx, [f.translate(ctx) for f in facts], seed))

    def solve(ctx, fs, seed):
        s = z3.Solver(ctx=ctx)
        s.set("timeout", budget_ms)
        s.set("random_seed", seed)
        s.add(*fs)
        return s.check(), s

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        running = {pool.submit(solve, *job): job[0] for job in jobs}
        for done in as_completed(running):
            r, s = done.result()
            if r == z3.unknown:
                continue
            for other, ctx in running.items():
                if other is not done:
                    ctx.interrupt()
            if r == z3.sat:
                return z3.sat, s.model().translate(z3.main_ctx())
            return z3.unsat, None
    return z3.unknown, None


def _py_holds(src: str, env: dict) -> bool:
    """Evaluate one contract line in Python on concrete values (True if it cannot be evaluated)."""
    try:
        return bool(eval(compile(src, "<contract>", "eval"), {"__builtins__": builtins, **env}))
    except Exception:
        return True


def _falls(new: list, old: list):
    """Is `new` below `old` in the lexicographic order of int tuples where a part counts as falling
    only from a non-negative value: at the first part that differs, new < old and old >= 0. That
    order is well-founded, so measures that fall in it prove induction and termination."""
    options = []
    for i in range(len(old)):
        same_before = [new[j] == old[j] for j in range(i)]
        options.append(z3.And(*same_before, new[i] < old[i], old[i] >= 0))
    return z3.Or(*options)


_LEX_HINT = (" in lexicographic order (at the first part that changes, it must fall, from a value "
             "that was not negative)")


def _measure_src(callee) -> str | None:
    """A callee's measure: written in its docstring, or inferred by the engine (`measure`)."""
    return getattr(callee, "measure", None) or callee.spec.decreases


def _mentions(names: set, *exprs) -> bool:
    """Does any of the expressions use a constant with one of these names?"""
    if not names:
        return False
    seen, stack = set(), list(exprs)
    while stack:
        x = stack.pop()
        if x.get_id() in seen:
            continue
        seen.add(x.get_id())
        if z3.is_const(x) and x.decl().name() in names:
            return True
        stack.extend(x.children())
    return False


def _has_quantifier(e) -> bool:
    if z3.is_quantifier(e):  # includes lambdas
        return True
    return any(_has_quantifier(c) for c in e.children())


class Prover:
    def __init__(self, fn: ast.FunctionDef, pre: list[str], post: list[str],
                 timeout_ms: int = 5000, loop_bound: int = 5, list_bound: int | None = None,
                 loop_specs: dict | None = None, use_invariants: bool = True,
                 lemmas: dict | None = None, using: list[str] | None = None,
                 callees: dict | None = None, use_contracts: bool = True, decreases: str | None = None,
                 group: set | None = None, max_inline: int = MAX_INLINE):
        self.fn = fn
        # Recursion: with a `decreases:` measure, a recursive call uses this function's own
        # contract (the induction hypothesis), checked by the measure obligations.
        self.decreases = decreases
        self._measure0 = None               # the measure on the function's own parameters
        self.measure_obligations: list[tuple] = []
        self.ih_names: set[str] = set()     # constants standing for recursive-call results
        self.recursion_by_induction = False
        # Mutual recursion: the functions (this one included) whose contracts may be used as the
        # induction hypothesis: members of this function's call cycle that have a measure.
        self.group = set(group) if group is not None else ({fn.name} if decreases else set())
        self.used_group: set[str] = set()   # group members whose contracts this proof relied on
        # Lemmas of the file (name -> object with .node, .spec and .proved), and the `using:` lines
        # whose instances become known facts here.
        self.lemmas = lemmas or {}
        self.using = using or []
        # Other functions of the file (name -> object with .node, .spec, .loops and .proved). A call
        # uses the callee's contract when that contract is fully proved (and use_contracts is on);
        # otherwise the callee's body is inlined.
        self.callees = callees or {}
        self.use_contracts = use_contracts
        self.call_facts: list = []          # what summarized calls guarantee; assumed in every check
        self.summary_names: set[str] = set()  # constants standing for summarized call results
        self.deep_calls: list = []          # path conditions of calls nested past MAX_INLINE
        self.calls_by_contract: set[str] = set()
        self.calls_inlined: set[str] = set()
        self._call_depth = 0
        self.max_inline = max_inline         # call nesting followed when inlining
        # Loops with `# invariant:` comments (keyed by line) are proved inductively when
        # use_invariants is on; every other loop is unrolled up to loop_bound. Callees' loops are
        # included, for inlining (line numbers are unique within a file).
        self.loop_specs = {**{line: spec for c in self.callees.values() for line, spec in c.loops.items()},
                           **(loop_specs or {})}
        self.use_invariants = use_invariants
        self.inv_obligations: list[tuple] = []  # (guard, condition, message, (line, candidate) or None)
        self.havoc_names: set[str] = set()      # constants standing for "any state the invariant allows"
        self.unproved_termination: set[int] = set()  # while loops with an invariant but no `decreases`
        self.pre_src = pre
        self.post_src = post
        self.timeout_ms = timeout_ms
        self.loop_bound = loop_bound
        # With list_bound set, every list argument has at most that many items, and `all`/`any`/`in`
        # /`==` in contracts expand to finite formulas instead of quantifiers.
        self.list_bound = list_bound
        self._expanding = False
        self._assume: list = []  # side conditions that keep an expansion exact (domain limits)
        self.symbols: dict = {}
        self.paths: list[tuple] = []        # (path condition, kind, value)
        self.obligations: list[tuple] = []  # (guard, condition, message)
        self.cutoffs: list = []             # path conditions of loops cut at the bound
        self.steps = 0
        self.pre = z3.BoolVal(True)
        self.cheap_pre = self.pre           # pre without quantifiers, for path pruning
        self.quantified_pre = False
        self.domain = self.pre              # inputs the result speaks for
        self.combined = None                # the return value as one expression, once proved
        self.bounded = False
        self.abstract = False

    # ---------- list helpers that depend on the expansion mode ----------
    def _bound_instances(self, n_expr):
        """In expansion mode: how many instances to write out, and the side condition that makes
        that many enough."""
        n = self.list_bound + 1
        self._assume.append(n_expr <= n)
        return n

    def _eq(self, a, b):
        if _is_list(a) or _is_list(b):
            a, b = _list(a, "left side of =="), _list(b, "right side of ==")
            if self._expanding:
                n = self._bound_instances(a.n)
                same = [z3.Implies(j < a.n, a.at(j) == b.at(j)) for j in range(n)]
                return z3.And(a.n == b.n, *same)
            k = z3.Int(f"__eq{next(_fresh)}")
            return z3.And(a.n == b.n, z3.ForAll([k], z3.Implies(z3.And(0 <= k, k < a.n), a.at(k) == b.at(k))))
        a, b = _same_sort(a, b)
        return a == b

    def _contains(self, lst: ZList, x):
        if self._expanding:
            n = self._bound_instances(lst.n)
            return z3.Or(*[z3.And(j < lst.n, lst.at(j) == x) for j in range(n)])
        q = z3.Int(f"__in{next(_fresh)}")
        arr, first = lst.span()  # over the underlying array's own indices (see ZList)
        return z3.Exists([q], z3.And(first <= q, q < first + lst.n, z3.Select(arr, q) == x))

    # ---------- expressions ----------
    def expr(self, node: ast.expr, env: dict, guard, obl: list):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return z3.BoolVal(node.value)
            if isinstance(node.value, int):
                return z3.IntVal(node.value)
            raise Unsupported(f"constant {node.value!r}")
        if isinstance(node, ast.Name):
            if node.id in env and node.id != _PARAMS:
                return env[node.id]
            raise Unsupported(f"name `{node.id}`")
        if isinstance(node, ast.List):
            return _list_of([self.expr(e, env, guard, obl) for e in node.elts])
        if isinstance(node, ast.BinOp):
            a = self.expr(node.left, env, guard, obl)
            b = self.expr(node.right, env, guard, obl)
            op = type(node.op)
            if _is_list(a) or _is_list(b):
                if op is ast.Add:
                    return _concat(_list(a, "left side"), _list(b, "right side"))
                raise Unsupported(f"list operator `{ast.unparse(node)}`")
            a, b = _int(a), _int(b)
            if op is ast.Add:
                return a + b
            if op is ast.Sub:
                return a - b
            if op is ast.Mult:
                return a * b
            if op in (ast.FloorDiv, ast.Mod):
                obl.append((guard, b != 0, f"ZeroDivisionError: `{ast.unparse(node.right)}` can be 0"))
                return py_floordiv(a, b) if op is ast.FloorDiv else py_mod(a, b)
            if op is ast.Pow and isinstance(node.right, ast.Constant) and node.right.value in range(0, 9):
                out = z3.IntVal(1)
                for _ in range(node.right.value):
                    out = out * a
                return out
            raise Unsupported(f"operator `{ast.unparse(node)}`")
        if isinstance(node, ast.UnaryOp):
            v = self.expr(node.operand, env, guard, obl)
            if isinstance(node.op, ast.Not):
                return z3.Not(_bool(v))
            if isinstance(node.op, ast.USub):
                return -_int(v)
            if isinstance(node.op, ast.UAdd):
                return _int(v)
            raise Unsupported(f"operator `{ast.unparse(node)}`")
        if isinstance(node, ast.BoolOp):
            parts, g = [], guard
            for value in node.values:  # later operands only run when earlier ones allow it
                e = _bool(self.expr(value, env, g, obl))
                parts.append(e)
                g = z3.And(g, e) if isinstance(node.op, ast.And) else z3.And(g, z3.Not(e))
            return z3.And(*parts) if isinstance(node.op, ast.And) else z3.Or(*parts)
        if isinstance(node, ast.Compare):
            left = self.expr(node.left, env, guard, obl)
            parts = []
            for op, comp in zip(node.ops, node.comparators):
                right = self.expr(comp, env, guard, obl)
                a, b = left, right
                if isinstance(op, ast.Eq):
                    parts.append(self._eq(a, b))
                elif isinstance(op, ast.NotEq):
                    parts.append(z3.Not(self._eq(a, b)))
                elif isinstance(op, ast.Lt):
                    parts.append(_int(a) < _int(b))
                elif isinstance(op, ast.LtE):
                    parts.append(_int(a) <= _int(b))
                elif isinstance(op, ast.Gt):
                    parts.append(_int(a) > _int(b))
                elif isinstance(op, ast.GtE):
                    parts.append(_int(a) >= _int(b))
                elif isinstance(op, (ast.In, ast.NotIn)):
                    has = self._contains(_list(b, "right side of `in`"), _int(a))
                    parts.append(has if isinstance(op, ast.In) else z3.Not(has))
                else:
                    raise Unsupported(f"comparison `{ast.unparse(node)}`")
                left = right
            return parts[0] if len(parts) == 1 else z3.And(*parts)
        if isinstance(node, ast.IfExp):
            t = _bool(self.expr(node.test, env, guard, obl))
            a = self.expr(node.body, env, z3.And(guard, t), obl)
            b = self.expr(node.orelse, env, z3.And(guard, z3.Not(t)), obl)
            return _ite(t, a, b)
        if isinstance(node, ast.Subscript):
            lst = _list(self.expr(node.value, env, guard, obl), f"`{ast.unparse(node.value)}`")
            n = lst.n
            if isinstance(node.slice, ast.Slice):
                if node.slice.step is not None:
                    raise Unsupported("slices with a step")

                def bound(part, default, clamp_above=True):
                    if part is None:
                        return default
                    v = _int(self.expr(part, env, guard, obl))
                    if not clamp_above:  # a start past the end only matters for the length
                        return z3.If(v < 0, z3.If(v + n < 0, 0, v + n), v)
                    return z3.If(v < 0, z3.If(v + n < 0, 0, v + n), z3.If(v > n, n, v))

                lower = node.slice.lower
                return _slice(lst, bound(lower, z3.IntVal(0)), bound(node.slice.upper, n),
                              offset=bound(lower, z3.IntVal(0), clamp_above=False))
            idx = _int(self.expr(node.slice, env, guard, obl))
            return lst.at(self._index(lst, idx, guard, obl, node.slice))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            return self._call(node, env, guard, obl)
        raise Unsupported(f"expression `{ast.unparse(node)}`")

    def _index(self, lst: ZList, idx, guard, obl, src):
        n = lst.n
        obl.append((guard, z3.And(idx >= -n, idx < n), f"IndexError: index `{ast.unparse(src)}` can be out of range"))
        return z3.If(idx < 0, idx + n, idx)

    def _measure_of(self, src: str, env: dict, guard, obl=None) -> list:
        """A `decreases:` measure as a list of int expressions: `n` gives one part, `m, n` two.
        Non-integer parts map to well-founded integer orders: a list counts by its length (never
        negative), so `decreases: xs` fits recursion on `xs[1:]`; a bool counts False below True."""
        node = ast.parse(src, mode="eval").body
        parts = node.elts if isinstance(node, ast.Tuple) else [node]
        out = []
        for part in parts:
            value = self.expr(part, env, guard, [] if obl is None else obl)
            out.append(value.n if _is_list(value) else _int(value))
        return out

    def _summarize(self, name, pre_src, post_src, penv, ret_kind, guard, obl, line, names: set):
        """A call replaced by its contract: check the preconditions on the arguments, then assume
        the postconditions for a fresh result (registered in `names`, so failures that depend on
        it are recognised as "the contract may be too weak")."""
        saved, self._assume = self._assume, []
        pre = [(src, self.condition(src, penv, guard)) for src in pre_src]
        for src, cond in pre:
            obl.append((guard, cond, f"call to `{name}` on line {line} can break its precondition `{src}`"))
        result, facts = _fresh_value(ret_kind, f"{name}()@{line}#{next(_fresh)}")
        for e in _value_exprs(result):
            names.add(e.decl().name())
        renv = {**penv, "result": result, "__return__": result}
        post = [self.condition(src, renv, guard) for src in post_src]
        self.call_facts += facts + self._assume
        self.call_facts.append(z3.Implies(z3.And(guard, *[c for _, c in pre]), z3.And(z3.BoolVal(True), *post)))
        self._assume = saved
        return result

    def _user_call(self, node: ast.Call, env, guard, obl):
        """A call to another function of the file: by its proved contract, or inlined."""
        name = node.func.id
        callee = self.callees[name]
        fn = callee.node
        a = fn.args
        if a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or a.defaults:
            raise Unsupported(f"calls to `{name}`, which has defaults, *args, **kwargs or keyword-only parameters")
        if len(node.args) != len(a.args):
            raise Unsupported(f"`{ast.unparse(node)}` passes {len(node.args)} argument(s); `{name}` takes {len(a.args)}")
        penv = {}
        for param, arg in zip(a.args, node.args):
            value = self.expr(arg, env, guard, obl)
            want = _sort_of(param.annotation, f"parameter `{param.arg}` of `{name}`")
            if _kind(value) == K_BOOL and want == K_INT:
                value = _int(value)
            if _kind(value) != want:
                raise Unsupported(f"`{ast.unparse(node)}`: `{ast.unparse(arg)}` is not a {want}")
            penv[param.arg] = value
        ret_kind = _sort_of(fn.returns, f"return type of `{name}`")
        line = getattr(node, "lineno", "?")

        if (name in self.group and self.use_contracts and self._measure0 is not None
                and _measure_src(callee) and callee.spec.post):
            # A recursive call (direct, or through other functions of the same call cycle): use the
            # callee's contract as the induction hypothesis. Sound (well-founded induction over the
            # measures) if the callee's measure on these arguments is below this function's measure
            # on entry, in the well-founded order `_falls` checks. Every member of the cycle is
            # proved this way, so the hypotheses hold jointly.
            self.recursion_by_induction = True
            self.used_group.add(name)
            mine, theirs = self.decreases, _measure_src(callee)
            measure = self._measure_of(theirs, penv, guard)
            if name == self.fn.name:
                what = f"recursive call on line {line} does not decrease `{mine}`"
            else:
                what = (f"call to `{name}` on line {line} does not decrease the measure "
                        f"(`{theirs}` there must be below `{mine}` here)")
            if len(measure) != len(self._measure0):
                self.measure_obligations.append((guard, z3.BoolVal(False), (
                    f"`{self.fn.name}` and `{name}` call each other but their measures have different "
                    f"lengths (`{mine}` and `{theirs}`); give them the same number of parts")))
            elif len(measure) == 1:  # the familiar two-part check, with a message for each part
                self.measure_obligations.append((guard, self._measure0[0] >= 0,
                                                 f"`{mine}` can be negative when `{self.fn.name}` recurses (line {line})"))
                self.measure_obligations.append((guard, measure[0] < self._measure0[0], what))
            else:
                self.measure_obligations.append((guard, _falls(measure, self._measure0), what + _LEX_HINT))
            return self._summarize(name, callee.spec.pre, callee.spec.post, penv, ret_kind, guard, obl, line,
                                   self.ih_names)

        if self.use_contracts and callee.proved and fn is not self.fn and callee.spec.post:
            # Summary: sound because the callee's contract is proved for all valid inputs.
            self.calls_by_contract.add(name)
            return self._summarize(name, callee.spec.pre, callee.spec.post, penv, ret_kind, guard, obl, line,
                                   self.summary_names)

        if self._call_depth >= self.max_inline:
            # Too deep (usually recursion): leave these executions out, like a loop past its bound.
            self.deep_calls.append(guard)
            result, facts = _fresh_value(ret_kind, f"{name}()@{line}#deep{next(_fresh)}")
            self.call_facts += facts
            return result

        # Inline: run the callee's body on these arguments, collecting its own paths.
        self.calls_inlined.add(name)
        saved_paths, self.paths = self.paths, []
        self._call_depth += 1
        try:
            lists = frozenset(n for n, v in penv.items() if _is_list(v))  # the caller's objects
            self.run(fn.body, {**penv, _PARAMS: lists}, guard,
                     lambda e, p: self.paths.append((p, "none", None)), None)
            inner = self.paths
        finally:
            self.paths = saved_paths
            self._call_depth -= 1
        returns = []
        for p, kind, value in inner:
            if kind == "return":
                if _kind(value) == K_BOOL and ret_kind == K_INT:
                    value = _int(value)
                if _kind(value) != ret_kind:
                    raise Unsupported(f"`{name}` returns a {_kind(value)} where its annotation says {ret_kind}")
                returns.append((p, value))
            else:  # this path must be impossible, or the call fails
                what = f"raises {value}" if kind == "raise" else "reaches the end of `" + name + "` and returns None"
                obl.append((p, z3.BoolVal(False), f"call to `{name}` on line {line} {what}"))
        if not returns:
            return _fresh_value(ret_kind, f"{name}()@{line}#none{next(_fresh)}")[0]
        result = returns[-1][1]
        for p, value in reversed(returns[:-1]):
            result = _ite(p, value, result)
        return result

    def _call(self, node: ast.Call, env, guard, obl):
        name = node.func.id
        if name in self.callees and name not in self.lemmas:  # the file's functions shadow builtins
            return self._user_call(node, env, guard, obl)
        if name in ("all", "any") and len(node.args) == 1 and isinstance(node.args[0], ast.GeneratorExp):
            return self._quantifier(name, node.args[0], env, guard, obl)
        args = [self.expr(a, env, guard, obl) for a in node.args]
        if name == "len" and len(args) == 1:
            return _list(args[0], "argument of len()").n
        if name == "list" and len(args) == 1:
            return _list(args[0], "argument of list()")
        if name == "sum" and len(args) == 1:
            lst = _list(args[0], "argument of sum()")
            return _rec("sum")(lst.arr, lst.n)
        if name in ("min", "max") and len(args) == 1:
            lst = _list(args[0], f"argument of {name}()")
            obl.append((guard, lst.n > 0, f"ValueError: {name}() of an empty list"))
            return _rec(name)(lst.arr, lst.n)
        if name == "abs" and len(args) == 1:
            x = _int(args[0])
            return z3.If(x >= 0, x, -x)
        if name in ("min", "max") and len(args) >= 2:
            out = _int(args[0])
            for x in map(_int, args[1:]):
                out = z3.If(x < out, x, out) if name == "min" else z3.If(x > out, x, out)
            return out
        if name == "bool" and len(args) == 1:
            return _bool(args[0])
        if name == "int" and len(args) == 1 and not _is_list(args[0]) and (z3.is_bool(args[0]) or z3.is_int(args[0])):
            return _int(args[0])
        raise Unsupported(f"call `{ast.unparse(node)}`")

    def _range_args(self, call: ast.Call, env, guard, obl):
        args = [_int(self.expr(a, env, guard, obl)) for a in call.args]
        if not 1 <= len(args) <= 3 or call.keywords:
            raise Unsupported(f"`{ast.unparse(call)}`")
        start, stop = (z3.IntVal(0), args[0]) if len(args) == 1 else (args[0], args[1])
        step = 1
        if len(args) == 3:
            s = z3.simplify(args[2])
            if not z3.is_int_value(s) or s.as_long() == 0:
                raise Unsupported("range() with a step that is not a non-zero constant")
            step = s.as_long()
        return start, stop, step

    def _generator_source(self, it: ast.expr, env, guard, obl):
        """For `for v in <it>`: (range bounds, None) or (None, list)."""
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range":
            start, stop, step = self._range_args(it, env, guard, obl)
            if step != 1:
                raise Unsupported("range() with a step inside all()/any()")
            return (start, stop), None
        return None, _list(self.expr(it, env, guard, obl), f"`{ast.unparse(it)}`")

    def _quantifier(self, kind, gen: ast.GeneratorExp, env, guard, obl):
        """all()/any() over one or more `for` clauses, e.g.
        all(xs[i] <= xs[j] for i in range(len(xs)) for j in range(i, len(xs)))."""
        for comp in gen.generators:
            if not isinstance(comp.target, ast.Name) or comp.is_async:
                raise Unsupported(f"generator `{ast.unparse(gen)}`")
        if self._expanding:
            return self._expanded_quantifier(kind, gen, 0, env, guard, obl)
        qs, constraints, inner, g = [], [], env, guard
        for comp in gen.generators:
            q = z3.Int(f"__q{next(_fresh)}")
            bounds, lst = self._generator_source(comp.iter, inner, g, obl)
            if bounds:
                inside, value = z3.And(bounds[0] <= q, q < bounds[1]), q
            else:
                arr, first = lst.span()  # over the underlying array's own indices (see ZList)
                inside, value = z3.And(first <= q, q < first + lst.n), z3.Select(arr, q)
            inner = {**inner, comp.target.id: value}
            g = z3.And(g, inside)
            conds = [_bool(self.expr(c, inner, g, obl)) for c in comp.ifs]
            g = z3.And(g, *conds)
            qs.append(q)
            constraints += [inside, *conds]
        body = _bool(self.expr(gen.elt, inner, g, obl))
        if kind == "all":
            return z3.ForAll(qs, z3.Implies(z3.And(*constraints), body))
        return z3.Exists(qs, z3.And(*constraints, body))

    def _expanded_quantifier(self, kind, gen: ast.GeneratorExp, level, env, guard, obl):
        """all()/any() as a finite And/Or over list_bound + 1 instances per `for` clause. A side
        condition (added to `_assume`) limits the domain to executions where that many instances
        cover each range."""
        if level == len(gen.generators):
            return _bool(self.expr(gen.elt, env, guard, obl))
        comp = gen.generators[level]
        bounds, lst = self._generator_source(comp.iter, env, guard, obl)
        if bounds:
            start, stop = bounds
            n = self._bound_instances(stop - start)
            items = [(start + j < stop, start + j) for j in range(n)]
        else:
            n = self._bound_instances(lst.n)
            items = [(z3.IntVal(j) < lst.n, lst.at(j)) for j in range(n)]
        terms = []
        for inside, value in items:
            inner = {**env, comp.target.id: value}
            conds = [_bool(self.expr(c, inner, z3.And(guard, inside), obl)) for c in comp.ifs]
            sub = self._expanded_quantifier(kind, gen, level + 1, inner, z3.And(guard, inside, *conds), obl)
            terms.append(z3.Implies(z3.And(inside, *conds), sub) if kind == "all"
                         else z3.And(inside, *conds, sub))
        return z3.And(*terms) if kind == "all" else z3.Or(*terms)

    def lemma_fact(self, src: str, env: dict):
        """The instance of a proved lemma named by a `using:` line, e.g. `sorted_pairwise(xs)`:
        its hypotheses imply its conclusion, for these particular arguments. A concrete instance
        is far easier for Z3 to use than the lemma as a universally quantified axiom."""
        call = ast.parse(src, mode="eval").body
        name = call.func.id
        lemma = self.lemmas.get(name)
        if lemma is None or not lemma.proved:
            raise Unsupported(f"`using: {src}` names no proved lemma")
        params = lemma.node.args.args
        if len(call.args) != len(params):
            raise Unsupported(f"`using: {src}` passes {len(call.args)} argument(s); `{name}` takes {len(params)}")
        lenv = {}
        for param, arg in zip(params, call.args):
            value = self.expr(arg, env, z3.BoolVal(True), [])
            want = _sort_of(param.annotation, f"lemma parameter `{param.arg}`")
            if _kind(value) != want:
                raise Unsupported(f"`using: {src}`: `{ast.unparse(arg)}` is not a {want}")
            lenv[param.arg] = value
        hyp = [self.condition(s, lenv) for s in lemma.spec.pre]
        concl = [self.condition(s, lenv) for s in lemma.spec.post]
        return z3.Implies(z3.And(z3.BoolVal(True), *hyp), z3.And(z3.BoolVal(True), *concl))

    def condition(self, src: str, env: dict, guard=z3.BoolVal(True)):
        """A contract line as a Z3 formula. Expansion side conditions accumulate in `_assume`."""
        self._expanding = self.list_bound is not None
        try:
            return _bool(self.expr(ast.parse(src, mode="eval").body, env, guard, []))
        finally:
            self._expanding = False

    # ---------- statements ----------
    @staticmethod
    def _bind(env: dict, name: str, value) -> dict:
        return {**env, name: value, _PARAMS: env.get(_PARAMS, frozenset()) - {name}}

    def _local_list(self, env: dict, name: str) -> ZList:
        if name in env.get(_PARAMS, frozenset()):
            raise Unsupported(f"changes the argument `{name}` in place")
        if name not in env:
            raise Unsupported(f"name `{name}`")
        return _list(env[name], f"`{name}`")

    def _assign(self, target: ast.expr, value: ast.expr, env: dict, pc) -> dict:
        if isinstance(target, ast.Name):
            return self._bind(env, target.id, self.expr(value, env, pc, self.obligations))
        if (isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple)
                and len(target.elts) == len(value.elts) and all(isinstance(t, ast.Name) for t in target.elts)):
            values = [self.expr(v, env, pc, self.obligations) for v in value.elts]  # all before any bind
            for t, v in zip(target.elts, values):
                env = self._bind(env, t.id, v)
            return env
        if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                and not isinstance(target.slice, ast.Slice)):
            lst = self._local_list(env, target.value.id)
            idx = _int(self.expr(target.slice, env, pc, self.obligations))
            i = self._index(lst, idx, pc, self.obligations, target.slice)
            v = _int(self.expr(value, env, pc, self.obligations))
            return {**env, target.value.id: ZList(z3.Store(lst.arr, i, v), lst.n)}
        raise Unsupported(f"assignment to `{ast.unparse(target)}`")

    def _maybe(self, pc, cond) -> bool:
        """Pruning while exploring: may `pc ∧ cond` happen? Unbounded lists: only drop branches
        that simplify to False (infeasible branches are dropped at the final checks anyway, and a
        solver call per branch made loop-heavy code slow). Bounded lists: ask Z3, which is fast
        there and stops loops from unrolling past what the list sizes allow. Unknown counts as
        possible."""
        if z3.is_false(z3.simplify(cond)):
            return False
        if self.list_bound is None:
            return True
        s = z3.Solver()
        s.set("timeout", 200)
        s.add(self.cheap_pre, pc, cond)
        return s.check() != z3.unsat

    def _tick(self):
        self.steps += 1
        if self.steps > MAX_STEPS or len(self.paths) + len(self.cutoffs) > MAX_PATHS:
            raise Unsupported(f"too many paths (more than {MAX_PATHS})")

    def run(self, stmts: list[ast.stmt], env: dict, pc, k, loop: _Loop | None) -> None:
        """Execute `stmts`, then hand the state to continuation `k` if they finish normally."""
        for i, s in enumerate(stmts):
            self._tick()
            if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str):
                continue
            if isinstance(s, ast.Pass):
                continue
            if (isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Name)
                    and s.value.func.id in self.callees):
                self.expr(s.value, env, pc, self.obligations)  # a call for its checks; result unused
                continue
            if isinstance(s, ast.Assign) and len(s.targets) == 1:
                env = self._assign(s.targets[0], s.value, env, pc)
                continue
            if isinstance(s, ast.AnnAssign) and s.value is not None:
                env = self._assign(s.target, s.value, env, pc)
                continue
            if isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name):
                if s.target.id in env.get(_PARAMS, frozenset()):
                    raise Unsupported(f"changes the argument `{s.target.id}` in place")
                as_binop = ast.BinOp(left=ast.Name(s.target.id, ast.Load()), op=s.op, right=s.value)
                env = {**env, s.target.id: self.expr(as_binop, env, pc, self.obligations)}
                continue
            if (isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
                    and isinstance(s.value.func, ast.Attribute) and s.value.func.attr == "append"
                    and isinstance(s.value.func.value, ast.Name) and len(s.value.args) == 1):
                name = s.value.func.value.id
                lst = self._local_list(env, name)
                item = _int(self.expr(s.value.args[0], env, pc, self.obligations))
                env = {**env, name: ZList(z3.Store(lst.arr, lst.n, item), lst.n + 1)}
                continue
            if isinstance(s, ast.Return):
                if s.value is None:
                    self.paths.append((pc, "none", None))
                else:
                    self.paths.append((pc, "return", self.expr(s.value, env, pc, self.obligations)))
                return
            if isinstance(s, ast.Raise):
                self.paths.append((pc, "raise", ast.unparse(s.exc) if s.exc else "raise"))
                return
            if isinstance(s, ast.Assert):
                cond = _bool(self.expr(s.test, env, pc, self.obligations))
                self.obligations.append((pc, cond, f"assert `{ast.unparse(s.test)}` can fail"))
                pc = z3.And(pc, cond)
                continue
            if isinstance(s, (ast.Break, ast.Continue)):
                if loop is None:
                    raise Unsupported("break/continue outside a loop")
                (loop.brk if isinstance(s, ast.Break) else loop.cont)(env, pc)
                return

            rest = stmts[i + 1:]

            def after(e, p, rest=rest):
                self.run(rest, e, p, k, loop)

            if isinstance(s, ast.If):
                c = _bool(self.expr(s.test, env, pc, self.obligations))
                for cond, body in ((c, s.body), (z3.Not(c), s.orelse)):
                    if self._maybe(pc, cond):
                        self.run(body, env, z3.And(pc, cond), after, loop)
                return
            if isinstance(s, ast.For):
                self._for(s, env, pc, after, loop)
                return
            if isinstance(s, ast.While):
                self._while(s, env, pc, after, loop)
                return
            raise Unsupported(f"`{type(s).__name__.lower()}` statement on line {s.lineno}")
        k(env, pc)

    # ---------- loops with invariants ----------
    @staticmethod
    def _modified(body: list[ast.stmt]) -> set[str]:
        """Names the loop body may rebind or change (the variables an iteration can affect)."""
        names: set[str] = set()

        def target(t):
            if isinstance(t, ast.Name):
                names.add(t.id)
            elif isinstance(t, (ast.Tuple, ast.List)):
                for e in t.elts:
                    target(e)
            elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                names.add(t.value.id)

        for node in ast.walk(ast.Module(body=body, type_ignores=[])):
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    target(t)
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.For)):
                target(node.target)
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and node.func.attr == "append" and isinstance(node.func.value, ast.Name)):
                names.add(node.func.value.id)
        return names

    def _invariants(self, spec, env, guard):
        """(source, formula, side conditions, is_candidate) for the loop's written invariants and
        its candidates on trial. A candidate the prover cannot express (say, comparing a list with
        an int) is skipped: being a guess, it is simply not part of the invariant."""
        out = []
        for src, candidate in [(s, False) for s in spec.invariants] + \
                              [(s, True) for s in getattr(spec, "candidates", [])]:
            self._assume = []
            try:
                formula = self.condition(src, env, guard)
            except (Unsupported, z3.Z3Exception):
                if candidate:
                    continue
                raise
            out.append((src, formula, list(self._assume), candidate))
        return out

    def _loop_facts(self, spec, env) -> list:
        """Instances of the loop's `# using:` lemmas on the state `env`. A proved lemma holds for
        any values, so assuming an instance at any state is sound."""
        out = []
        for src in getattr(spec, "using", []):
            self._assume = []
            out.append(self.lemma_fact(src, env))
            out += self._assume
        return out

    def _havoc(self, value, name: str, line: int):
        """A fresh unknown shaped like `value`, registered as loop state."""
        fresh, facts = _fresh_value(_kind(value), f"{name}@loop{line}#{next(_fresh)}")
        for e in _value_exprs(fresh):
            self.havoc_names.add(e.decl().name())
        return fresh, facts

    def _inductive(self, s, env, pc, after, outer, spec):
        """Prove a loop once for all iteration counts:
        entry      the invariant holds before the first iteration;
        step       from ANY state where it holds and the loop continues, one more iteration
                   keeps it (and lowers `decreases`, when given);
        exit       after the loop, assume only the invariant and the exit condition.
        The "any state" is a set of fresh constants (havoc) for every variable the body changes."""
        line = s.lineno
        if isinstance(s, ast.For):
            if not isinstance(s.target, ast.Name):
                raise Unsupported("for loops that unpack their target")
            if s.target.id in self._modified(s.body):
                raise Unsupported(f"the loop variable `{s.target.id}` is reassigned inside the loop")
        modified = self._modified(s.body)
        it = s.iter if isinstance(s, ast.For) else None
        is_range = isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"
        entry, counter, lst = env, None, None
        if is_range:
            start, stop, step = self._range_args(it, env, pc, self.obligations)
            if step != 1:
                raise Unsupported("loop invariants on range() with a step")
            counter = s.target.id               # the invariant sees i = the next value to process
            entry = self._bind(env, counter, start)
        elif it is not None:
            if "_index" in env:
                raise Unsupported("a variable named `_index` (reserved for loop invariants)")
            lst = _list(self.expr(it, env, pc, self.obligations), f"loop over `{ast.unparse(it)}`")
            counter = "_index"                  # items processed so far
            entry = {**env, counter: z3.IntVal(0)}

        # `# using:` lemma instances are assumed at each state the proof looks at: entry, the
        # arbitrary iteration state (so also at exit), and the state after one more iteration.
        at_entry = self._loop_facts(spec, entry)
        for src, f, assume, cand in self._invariants(spec, entry, pc):
            self.inv_obligations.append((z3.And(pc, *at_entry, *assume), f,
                                         f"invariant `{src}` (line {line}) does not hold when the loop starts",
                                         (line, src) if cand else None))

        h = dict(entry)
        auto = []
        for name in sorted(modified | ({counter} if counter else set())):
            if name in entry and name != _PARAMS:
                h[name], facts = self._havoc(entry[name], name, line)
                auto += facts
        if is_range:
            auto += [h[counter] >= start, z3.Or(h[counter] <= stop, h[counter] == start)]
        elif lst is not None:
            auto += [h[counter] >= 0, h[counter] <= lst.n]
        assumed = []
        for _, f, assume, _ in self._invariants(spec, h, pc):
            assumed += [f, *assume]
        base = z3.And(pc, *auto, *assumed, *self._loop_facts(spec, h))

        if is_range:
            go = h[counter] < stop
        elif lst is not None:
            go = h[counter] < lst.n
        else:
            go = _bool(self.expr(s.test, h, base, self.obligations))
        body_pc = z3.And(base, go)

        measure = None
        if spec.decreases:
            measure = self._measure_of(spec.decreases, h, body_pc, self.obligations)
            if len(measure) == 1:  # a tuple measure checks non-negativity inside `_falls`
                self.inv_obligations.append((body_pc, measure[0] >= 0, f"`{spec.decreases}` (line {line}) can be "
                                                                       f"negative while the loop runs", None))
        elif isinstance(s, ast.While):
            self.unproved_termination.add(line)

        def step_done(e, p):  # end of an iteration, normally or by `continue`
            nxt = {**e, counter: e[counter] + 1} if counter else e
            p = z3.And(p, *self._loop_facts(spec, nxt))
            for src, f, assume, cand in self._invariants(spec, nxt, p):
                self.inv_obligations.append((z3.And(p, *assume), f, f"invariant `{src}` (line {line}) is not "
                                                                    f"preserved by the loop body",
                                             (line, src) if cand else None))
            if measure is not None:
                later = self._measure_of(spec.decreases, nxt, p, self.obligations)
                falls = later[0] < measure[0] if len(measure) == 1 else _falls(later, measure)
                self.inv_obligations.append((p, falls, f"`{spec.decreases}` (line {line}) does not decrease on "
                                                       f"every iteration" + ("" if len(measure) == 1 else _LEX_HINT),
                                             None))

        body_env = self._bind(h, s.target.id, lst.at(h[counter])) if lst is not None else h
        self.run(s.body, body_env, body_pc, step_done, _Loop(after, step_done))

        if self._maybe(base, z3.Not(go)):
            exit_env = self._bind(h, counter, h[counter] - 1) if is_range else h  # Python keeps the last i
            self.run(s.orelse, exit_env, z3.And(base, z3.Not(go)), after, outer)

    def _is_abstract(self, *exprs) -> bool:
        """Does a condition depend on a loop's havoc state (so a failure may be the invariant's fault)?"""
        return _mentions(self.havoc_names, *exprs)

    # ---------- loops without invariants: unrolled ----------
    def _inductive_spec(self, s):
        spec = self.loop_specs.get(s.lineno)
        return spec if self.use_invariants and spec is not None and spec.inductive else None

    def _for(self, s: ast.For, env, pc, after, outer):
        if (spec := self._inductive_spec(s)) is not None:
            return self._inductive(s, env, pc, after, outer, spec)
        lemmas = self.loop_specs.get(s.lineno)  # `# using:` lines still apply to an unrolled loop
        if not isinstance(s.target, ast.Name):
            raise Unsupported("for loops that unpack their target")
        it = s.iter
        over_list = not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range")
        if not over_list:
            start, stop, step = self._range_args(it, env, pc, self.obligations)
            value = lambda i: start + i * step  # noqa: E731
            more = (lambda i: value(i) < stop) if step > 0 else (lambda i: value(i) > stop)  # noqa: E731
        else:
            lst = _list(self.expr(it, env, pc, self.obligations), f"loop over `{ast.unparse(it)}`")
            value = lambda i: lst.at(i)  # noqa: E731
            more = lambda i: lst.n > i  # noqa: E731
        name = s.target.id

        def iterate(i, env, pc):
            self._tick()
            go = more(i)
            if self._maybe(pc, z3.Not(go)):
                self.run(s.orelse, env, z3.And(pc, z3.Not(go)), after, outer)
            if not self._maybe(pc, go):
                return
            # lemma instances at this iteration's start; `_index` means the same as with invariants
            state = {**self._bind(env, name, value(i)), **({"_index": z3.IntVal(i)} if over_list else {})}
            cont = z3.And(pc, go, *self._loop_facts(lemmas, state))
            if i >= self.loop_bound:
                self.cutoffs.append(cont)
                return
            nxt = lambda e, p: iterate(i + 1, e, p)  # noqa: E731
            self.run(s.body, self._bind(env, name, value(i)), cont, nxt, _Loop(after, nxt))

        iterate(0, env, pc)

    def _while(self, s: ast.While, env, pc, after, outer):
        if (spec := self._inductive_spec(s)) is not None:
            return self._inductive(s, env, pc, after, outer, spec)
        lemmas = self.loop_specs.get(s.lineno)  # `# using:` lines still apply to an unrolled loop

        def iterate(i, env, pc):
            self._tick()
            c = _bool(self.expr(s.test, env, pc, self.obligations))
            if self._maybe(pc, z3.Not(c)):
                self.run(s.orelse, env, z3.And(pc, z3.Not(c)), after, outer)
            if not self._maybe(pc, c):
                return
            cont = z3.And(pc, c, *self._loop_facts(lemmas, env))
            if i >= self.loop_bound:
                self.cutoffs.append(cont)
                return
            nxt = lambda e, p: iterate(i + 1, e, p)  # noqa: E731
            self.run(s.body, env, cont, nxt, _Loop(after, nxt))

        iterate(0, env, pc)

    # ---------- solving ----------
    def _solver(self, *facts):
        s = z3.Solver()
        s.set("timeout", self.timeout_ms)
        s.add(*facts)
        return s

    SEEDS = (0, 1, 2, 3)
    QUICK_MS = 500

    def _decide(self, *facts, timeout_ms: int | None = None):
        """Check satisfiability. Most checks finish in milliseconds; for the rest, Z3's run time
        depends heavily on its random seed (an invariant step can take 2 s with one seed and 7 s
        with another, and some easy quantified formulas stall outright). So after one quick try,
        run several seeds in parallel and take the first decisive answer.
        Returns (result, model or None)."""
        budget = timeout_ms or self.timeout_ms
        s = self._solver(*facts)
        s.set("timeout", min(budget, self.QUICK_MS))
        r = s.check()
        if r != z3.unknown or budget <= self.QUICK_MS:
            return r, (s.model() if r == z3.sat else None)
        return _portfolio(facts, budget, self.SEEDS)

    def _call_context(self) -> list:
        return [*self.call_facts, *([z3.Not(z3.Or(*self.deep_calls))] if self.deep_calls else [])]

    def _check(self, *facts):
        """Is `pre ∧ facts` satisfiable? Tries the quantifier-free precondition first: if even that
        rules the case out, so does the full one. Returns (result, model or None).
        What summarized calls guarantee is assumed too, and calls nested past MAX_INLINE are left
        out (reported as a bound)."""
        facts = (*self._call_context(), *facts)
        if self.quantified_pre:
            if self._decide(self.cheap_pre, *facts)[0] == z3.unsat:
                return z3.unsat, None
            # quantified checks rarely succeed late; fail fast and let the caller retry
            return self._decide(self.pre, *facts, timeout_ms=min(self.timeout_ms, 2000))
        return self._decide(self.pre, *facts)

    @staticmethod
    def _py(model, e):
        if _is_list(e):
            n = model.eval(e.n, model_completion=True).as_long()
            return [Prover._py(model, e.at(i)) for i in range(max(n, 0))]
        if z3.is_bool(e):
            return z3.is_true(model.eval(e, model_completion=True))
        v = model.eval(e, model_completion=True)
        return v.as_long() if z3.is_int_value(v) else str(v)

    def _inputs(self, model) -> dict:
        return {name: self._py(model, sym) for name, sym in self.symbols.items()}

    def analyse(self) -> ProofResult:
        try:
            return self._analyse()
        except Unsupported as exc:
            return ProofResult("unsupported", str(exc))
        except z3.Z3Exception as exc:
            return ProofResult("unsupported", f"Z3 rejected the encoding: {exc}")

    def _analyse(self) -> ProofResult:
        a = self.fn.args
        if a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or a.defaults:
            raise Unsupported("defaults, *args, **kwargs or keyword-only parameters")
        domain_facts = []
        for arg in a.args:
            kind = _sort_of(arg.annotation, f"parameter `{arg.arg}`")
            self.symbols[arg.arg], facts = _fresh_value(kind, arg.arg)
            domain_facts += facts
        self.ret_kind = _sort_of(self.fn.returns, "return type")
        self._assume = []
        pre_parts = (domain_facts + [self.condition(p, self.symbols) for p in self.pre_src]
                     + [self.lemma_fact(u, self.symbols) for u in self.using] + self._assume)
        if self.list_bound is not None:
            pre_parts += [s.n <= self.list_bound for s in self.symbols.values() if _is_list(s)]
        self.pre = z3.And(z3.BoolVal(True), *pre_parts)

        if self._decide(self.pre)[0] == z3.unsat:
            return ProofResult("pre_unsat", "no input satisfies the preconditions")

        params = frozenset(n for n, s in self.symbols.items() if _is_list(s))
        cheap = [p for p in pre_parts if not _has_quantifier(p)]
        self.quantified_pre = len(cheap) < len(pre_parts)
        self.cheap_pre = z3.And(z3.BoolVal(True), *cheap)
        if self.decreases:
            self._measure0 = self._measure_of(self.decreases, self.symbols, z3.BoolVal(True))
        self.run(self.fn.body, {**self.symbols, _PARAMS: params}, z3.BoolVal(True),
                 lambda e, p: self.paths.append((p, "none", None)), None)

        # The first undecided check ends the attempt: the rest would likely time out too, and the
        # caller can retry with bounded lists (or fall back to testing).
        # Candidate invariants (Houdini) that fail are all collected, so the caller can drop them
        # in one round; a written invariant that fails ends the attempt as before. Proved only if
        # no candidate failed either: then candidates and invariants are inductive together.
        dropped = []
        for guard, cond, message, candidate in self.inv_obligations:
            if candidate is not None and candidate in dropped:
                continue
            r, model = self._check(guard, z3.Not(cond))
            if r == z3.unsat:
                continue
            if candidate is not None:  # not shown to be invariant (false, or undecided): drop it
                dropped.append(candidate)
                continue
            if r == z3.sat:
                return ProofResult("invariant_failed", message)
            return ProofResult("unknown", f"Z3 could not decide whether {message}")
        if dropped:
            return ProofResult("candidates_failed", f"{len(dropped)} candidate invariant(s) failed", dropped=dropped)
        # A measure that does not decrease is the annotation's fault (or real non-termination,
        # which the bounded fallback then shows as a cut-off), not a counterexample to the contract.
        for guard, cond, message in self.measure_obligations:
            r, model = self._check(guard, z3.Not(cond))
            if r == z3.sat:
                return ProofResult("measure_failed", message)
            if r == z3.unknown:
                return ProofResult("unknown", f"Z3 could not decide whether {message}")

        def failure(detail, model, conds, extra=None):
            # Past a loop proved by invariant, the state is "anything the invariant allows", so a
            # failure there may be the invariant's fault (too weak), not a real run of the code.
            if self._is_abstract(*conds):
                return ProofResult("invariant_failed", f"the loop invariants are too weak to rule out: {detail}")
            # Likewise a summarized call result is "anything the callee's contract allows".
            if _mentions(self.summary_names, *conds):
                return ProofResult("contract_failed", f"the contracts of called functions are too weak to rule "
                                                      f"out: {detail}")
            if _mentions(self.ih_names, *conds):
                return ProofResult("contract_failed", f"the proof by induction does not go through (the contracts "
                                                      f"assumed for recursive calls may be too weak, or the code "
                                                      f"may be wrong): {detail}")
            return ProofResult("counterexample", detail, {**self._inputs(model), **(extra or {})})

        for guard, cond, message in self.obligations:
            r, model = self._check(guard, z3.Not(cond))
            if r == z3.sat:
                return failure(message, model, [guard, cond])
            if r == z3.unknown:
                return ProofResult("unknown", f"Z3 could not decide whether {message}")

        returns = []
        for pc, kind, value in self.paths:
            if kind in ("raise", "none"):
                r, model = self._check(pc)
                if r == z3.sat:
                    detail = f"raises {value}" if kind == "raise" else "reaches the end and returns None"
                    return failure(detail, model, [pc])
                continue
            if _kind(value) == K_BOOL and self.ret_kind == K_INT:
                value = _int(value)
            if _kind(value) != self.ret_kind:
                raise Unsupported(f"returns a {_kind(value)} where the annotation says {self.ret_kind}")
            returns.append((pc, value))
            env = {**self.symbols, "result": value, "__return__": value}
            self._assume = []
            try:
                posts = [(src, self.condition(src, env, pc)) for src in self.post_src]
            except Unsupported as exc:
                return ProofResult("unsupported", f"postcondition uses {exc}")
            assume = list(self._assume)
            r, model = self._check(pc, *assume, z3.Not(z3.And(z3.BoolVal(True), *[p for _, p in posts])))
            if r == z3.sat:
                # Name the broken line by evaluating the contract in plain Python on the concrete
                # values (a Z3 model cannot always evaluate quantifiers such as `in` or `all`).
                returned = self._py(model, value)
                env = {**self._inputs(model), "result": returned, "__return__": returned}
                broken = [src for src, _ in posts if not _py_holds(src, env)]
                return failure(f"violates post: {broken[0] if broken else '?'}", model,
                               [pc, *_value_exprs(value)], {"returned": returned})
            if r == z3.unknown:
                return ProofResult("unknown", "Z3 could not decide a postcondition "
                                              "(timeout, quantifiers or nonlinear arithmetic)")

        combined = returns[-1][1] if returns else None
        for pc, value in reversed(returns[:-1]):
            combined = _ite(pc, value, combined)
        self.combined = combined
        # A cut-off only weakens the result if some valid input actually reaches it.
        self.cutoffs = [c for c in self.cutoffs if self._check(c)[0] != z3.unsat]
        # One query for all calls cut off too deep: whether any is reachable is all that matters
        # (they are left out of the domain either way). Nested recursion such as Ackermann's
        # creates many of them, and a check per call made that slow.
        if self.deep_calls and self._decide(self.pre, *self.call_facts, z3.Or(*self.deep_calls))[0] == z3.unsat:
            self.deep_calls = []
        self.bounded = bool(self.cutoffs or self.deep_calls) or self.list_bound is not None
        self.domain = z3.And(self.pre, *self._call_context(),
                             *([z3.Not(z3.Or(*self.cutoffs))] if self.cutoffs else []))
        # The return value then mentions havoc state or summarized call results: not concrete
        # enough for equivalence checks.
        self.abstract = bool(self.havoc_names or self.summary_names or self.ih_names)
        limits = []
        if self.list_bound is not None:
            limits.append(f"every list has at most {self.list_bound} items")
        if self.cutoffs:
            limits.append(f"every loop runs at most {self.loop_bound} times")
        if self.deep_calls:
            limits.append(f"calls are nested at most {self.max_inline} deep")
        when = f" when {' and '.join(limits)}" if limits else ""
        others = sorted(self.used_group - {self.fn.name})
        if others:
            recursion = (f"mutual recursion with {', '.join(f'`{n}`' for n in others)} proved by induction on "
                         f"the measures")
        else:
            recursion = f"recursion proved by induction on `{self.decreases}`" + (
                " (lexicographic)" if len(self._measure0 or []) > 1 else "")
        ways = (["loops proved by invariant"] if self.havoc_names else []) + \
               ([recursion] if self.recursion_by_induction else [])
        how = f" ({'; '.join(ways)})" if ways else ""
        return ProofResult("proved", f"all {len(returns)} path(s) satisfy the contract{how}{when}")

    # ---------- lemmas ----------
    def prove_lemma(self) -> ProofResult:
        """Prove `pre ⇒ post` for every value of the parameters (the body is not used).
        Tries a direct proof, then induction on each list's length and on each int parameter.
        A failing base case is a real counterexample; a failing step only means that induction
        did not work (the hypothesis may need strengthening)."""
        try:
            return self._prove_lemma()
        except Unsupported as exc:
            return ProofResult("unsupported", str(exc))
        except z3.Z3Exception as exc:
            return ProofResult("unsupported", f"Z3 rejected the encoding: {exc}")

    def _lemma_statement(self, env):
        hyp = [self.condition(s, env) for s in self.pre_src] + [self.lemma_fact(u, env) for u in self.using]
        concl = [self.condition(s, env) for s in self.post_src]
        return z3.Implies(z3.And(z3.BoolVal(True), *hyp), z3.And(z3.BoolVal(True), *concl))

    def _prove_lemma(self) -> ProofResult:
        if not self.post_src:
            raise Unsupported("a lemma needs at least one `post:` line (its conclusion)")
        kinds, facts = {}, []
        for arg in self.fn.args.args:
            kinds[arg.arg] = _sort_of(arg.annotation, f"lemma parameter `{arg.arg}`")
            self.symbols[arg.arg], f = _fresh_value(kinds[arg.arg], arg.arg)
            facts += f

        # A short direct attempt: lemmas worth writing usually need induction, and a direct proof
        # that has not succeeded quickly rarely succeeds later.
        r, model = self._decide(*facts, z3.Not(self._lemma_statement(self.symbols)),
                                timeout_ms=min(self.timeout_ms, 1500))
        if r == z3.unsat:
            return ProofResult("proved", "proved directly")
        if r == z3.sat:
            return ProofResult("counterexample", "the lemma does not hold", self._inputs(model))

        tried = []
        stmt = self._lemma_statement(self.symbols)
        lists = [n for n in kinds if kinds[n] == LIST]
        ints = [n for n in kinds if kinds[n] == K_INT]

        def grown(names, by=1):  # the same arrays, `by` items longer
            return {**self.symbols, **{n: ZList(self.symbols[n].arr, self.symbols[n].n + by) for n in names}}

        # Each plan: (label, base case, step). The base case is stated on the real parameters, so a
        # model of its negation is a genuine counterexample. The step holds the array(s) fixed: the
        # first n items of a list are the same array with length n.
        plans = []
        if len(lists) >= 2:
            # Several lists walked in step (e.g. "xs[i] <= ys[i] everywhere"): grow them all at once.
            # Base: some list is empty. Any tuple of lengths reduces to such a base by subtracting
            # its minimum, so this covers every input.
            ns = [self.symbols[n].n for n in lists]
            plans.append((f"the lengths of {', '.join(lists)} together",
                          [z3.Or(*[n == 0 for n in ns]), z3.Not(stmt)],
                          [*[n >= 0 for n in ns], stmt, z3.Not(self._lemma_statement(grown(lists)))]))
        for name in lists:
            n = self.symbols[name].n
            plans.append((f"len({name})", [n == 0, z3.Not(stmt)],
                          [n >= 0, stmt, z3.Not(self._lemma_statement(grown([name])))]))
        for name in ints:
            k = self.symbols[name]
            plans.append((name, [k <= 0, z3.Not(stmt)],  # every k <= 0 directly, then k -> k + 1
                          [k >= 0, stmt, z3.Not(self._lemma_statement({**self.symbols, name: k + 1}))]))

        for label, base, step in plans:
            r, model = self._decide(*facts, *base)
            if r == z3.sat:
                return ProofResult("counterexample", f"the lemma does not hold (base case of induction on {label})",
                                   self._inputs(model))
            if r == z3.unknown:
                tried.append(f"induction on {label}: base case undecided")
                continue
            r, _ = self._decide(*facts, *step)
            if r == z3.unsat:
                return ProofResult("proved", f"proved by induction on {label}")
            tried.append(f"induction on {label}: step " + ("fails" if r == z3.sat else "undecided"))
        detail = "; ".join(tried) if tried else "no int or list parameter to induct on"
        return ProofResult("unproved", f"Z3 could not prove it directly; {detail}")

    # ---------- spec-strength questions (call after a `proved` analyse) ----------
    def _fresh_post(self):
        """The postcondition with `result` left free, plus the facts it relies on."""
        fresh, facts = _fresh_value(self.ret_kind, "__any_result__")
        env = {**self.symbols, "result": fresh, "__return__": fresh}
        self._assume = []
        post = z3.And(z3.BoolVal(True), *[self.condition(src, env) for src in self.post_src])
        return fresh, post, facts + list(self._assume)

    def post_is_tautology(self) -> bool:
        """True when the postconditions hold for every possible return value."""
        _, post, assume = self._fresh_post()
        return self._decide(self.pre, *assume, z3.Not(post))[0] == z3.unsat

    def other_accepted_result(self) -> dict | None:
        """An input where a different return value would also satisfy the contract."""
        if self.combined is None:
            return None
        fresh, post, assume = self._fresh_post()
        r, m = self._decide(self.domain, *assume, post, z3.Not(self._eq(fresh, self.combined)))
        if r != z3.sat:
            return None
        return {"inputs": self._inputs(m), "returned": self._py(m, self.combined),
                "also_accepted": self._py(m, fresh)}

    def outlasted_by(self, other: "Prover") -> bool:
        """Is there an input on which this version finishes within the loop bound but `other` runs
        past it? For a single-point edit, that is almost always a loop that no longer terminates."""
        if not other.cutoffs:
            return False
        return self._decide(self.domain, z3.Or(*other.cutoffs))[0] == z3.sat

    def equivalent_to(self, other: "Prover") -> bool | None:
        """Whether two proved versions return the same value on every input both speak for."""
        if self.combined is None or other.combined is None:
            return None
        r = self._decide(self.domain, other.domain, z3.Not(self._eq(self.combined, other.combined)))[0]
        return None if r == z3.unknown else r == z3.unsat
