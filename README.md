<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/banner-dark.svg">
  <img alt="verigate: a CI gate for AI-written Python. Prove the code meets its contract. Prove the contract isn't vacuous." src="docs/banner-light.svg" width="100%">
</picture>

# verigate

[![tests](https://github.com/AndrejAngelovski/verigate/actions/workflows/tests.yml/badge.svg)](https://github.com/AndrejAngelovski/verigate/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

A CI gate for AI-written Python. It checks that the code meets its contract, and that the contract is not vacuous.

Most "verify AI code" tools stop at the first question. The second one matters as much: a model asked to make verification pass can write a contract that checks nothing, a failure described in *Verified but Vacuous* (arXiv 2611.05590). verigate answers both questions.

Prototype, 0.1.0. Python 3.12, Z3 and Hypothesis.

## Quick start

Install from GitHub and check the bundled examples:

```bash
pip install "verigate @ git+https://github.com/AndrejAngelovski/verigate"
verigate check examples/ai_generated.py
```

Or work from a clone:

```bash
git clone https://github.com/AndrejAngelovski/verigate && cd verigate
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/verigate check examples/ai_generated.py
.venv/bin/python -m pytest -q tests
```

`examples/ai_generated.py` contains deliberate bugs, so `verigate check` exits with status 1 on it: that is the gate working.

## Contracts

Write them in the docstring, one per line, in the PEP 316 style that CrossHair also reads:

```python
def clamp(x: int, lo: int, hi: int) -> int:
    """Limit x to the range [lo, hi].

    pre: lo <= hi
    post: lo <= result <= hi
    post: x < lo or x > hi or result == x
    """
```

`result` (or `__return__`) is the return value. Contracts are plain Python expressions; `all(...)` / `any(...)` may use several `for` clauses (`all(xs[i] <= xs[j] for i in range(len(xs)) for j in range(i, len(xs)))`).

### Loop invariants

Write them as comments directly above a loop. Comments leave the code unchanged at run time:

```python
def total_cents(prices: list[int]) -> int:
    """
    post: result == sum(prices)
    """
    total = 0
    # invariant: total == sum(prices[:_index])
    for p in prices:
        total += p
    return total


def drain(level: int, rate: int) -> int:
    """
    pre: level >= 0
    pre: rate > 0
    post: result == 0
    """
    # invariant: level >= 0
    # decreases: level
    while level > 0:
        level = max(level - rate, 0)
    return level
```

- In `for i in range(a, b)`, the invariant sees `i` as the next value to process (it equals `b` when the loop finishes).
- In `for x in xs`, `_index` is the number of items processed so far.
- `# decreases: <expr>` is optional. It names a quantity that stays non-negative and falls on every iteration, which proves a `while` loop terminates. Several parts (`# decreases: r, c`) are compared in order, as for recursion below. `for` loops always terminate. A `while` loop with invariants but no `# decreases:` gets one inferred from its condition (`while lo <= hi` suggests `hi - lo`); the note names it, or lists what was tried when none works.

With invariants, a loop is proved once for every number of iterations, so the result is `PROVED`, not `BOUNDED`. If an invariant fails (it does not hold at the start, the body does not preserve it, or it is too weak to prove the contract), verigate says which and where, then checks the loop by unrolling instead. A bad annotation never produces a false counterexample against the code.

**Automatic strengthening.** Written invariants are often true but incomplete (`total + i == n` without `0 <= i`). When they are too weak for the contract, or for a loop measure, verigate completes them with the Houdini algorithm before falling back to unrolling. It guesses simple facts: each variable the loop changes is non-negative; it is at most (or below) the length of a list parameter; it is at most or at least (one more than) a parameter or an earlier variable; and the same bounds between the two sides of the loop's comparisons (`while k != n` suggests `k <= n`). All guesses are assumed and checked together, exactly like written invariants (they hold at the start and are preserved); every guess that fails a check is dropped, and the round repeats until none fails. What survives is proved inductive, so the proof that uses it is sound, and a broken written invariant or a real bug is never covered up. The note lists the few guesses the proof needed, as `# invariant:` lines to add.

**Synthesis from scratch.** A loop with no annotation at all gets invariants found for it, with the same algorithm and the strengthening guesses plus templates read off the loop's code:

| Code in the loop | Guessed invariant |
| --- | --- |
| `for x in xs: total += x` | `total == init + sum(xs[:_index])` |
| `count += c` | `count == init + c * _index` (`i - start` in a `range` loop) |
| `for x in xs: out.append(f(x))` | `len(out) == _index`, `all(out[j] == f(xs[j]) for j in range(_index))` |
| `for x in xs: if cond(x): return ...` | `all(not cond(xs[j]) for j in range(_index))` |
| `while ...: a += c; b -= c` | `a + b == a0 + b0` (`a - b` when both rise) |
| `for i in range(len(xs)): total += xs[i]` | `total == init + sum(xs[:i])` |
| `if x > best: best = x` (or `<` for a minimum) | `_index == 0 or best == max(xs[:_index])`, `_index > 0 or best == init` |
| `if cond(x): count += 1` | `0 <= count <= _index` |
| `i = 0; while ...: ...; i += 1` | the `for` templates above, with `i` as the index |
| `if xs[mid] == t: return mid`, with `lo = mid + 1` / `hi = mid - 1` | `all(xs[j] != t for j in range(lo))`, `all(xs[j] != t for j in range(hi + 1, len(xs)))` |

`init`, `a0` and `b0` are the values assigned before the loop. The invariants that survive become the loop's own, so a `while` loop then also gets its measure inferred (`transfer` in the tests: `x + y == a + b` and `0 <= x`, then `decreases: x`). The note lists them as `# invariant:` lines to add. A binary search with no annotations at all proves this way, given a pairwise sortedness precondition: the two exclusion invariants, `lo >= 0` and `hi < len(xs)` are synthesized, then the measure `hi - lo` is inferred. When nothing works, the loop is unrolled as before (`BOUNDED`); written annotations are never replaced. A buggy loop keeps its real counterexample: every guess is checked like a written invariant.

### Lemmas

A lemma is a helper fact that verigate proves once and functions then use. Write it as a function whose docstring has a `lemma` line. Its `pre:` lines are the hypotheses and its `post:` lines the conclusion; the body is never used (`return True` is enough):

```python
def sorted_pairwise(xs: list[int]) -> bool:
    """Adjacent order implies order between any two positions.

    lemma
    pre: all(xs[i] <= xs[i + 1] for i in range(len(xs) - 1))
    post: all(xs[i] <= xs[j] for i in range(len(xs)) for j in range(i, len(xs)))
    """
    return True


def find_slot(slots: list[int], wanted: int) -> int:
    """
    pre: all(slots[i] <= slots[i + 1] for i in range(len(slots) - 1))
    using: sorted_pairwise(slots)
    post: ...
    """
```

- **Proving a lemma:** first directly, then by induction on each parameter in turn:
    - on a list's length: base case empty, step from n items to n + 1 on the same array;
    - on several lists' lengths together, for facts about lists walked in step;
    - on an int: every value ≤ 0 directly, then k to k + 1.
- **Using a lemma:** a `using: lemma(args)` line in a function's docstring adds that instance of the lemma (its hypotheses imply its conclusion, for these arguments) to what the proof may assume. Arguments are expressions over the function's parameters. A concrete instance is far easier for Z3 to use than a universally quantified axiom.
- **A lemma may use lemmas defined above it.** Functions may use any lemma in their file.
- **On loops:** a `# using: lemma(args)` comment above a loop (next to its invariants) applies the lemma to loop state, such as a list the loop builds. With invariants, the instance is assumed at loop entry, at the arbitrary iteration state (so also after the loop), and at the state after one more iteration. On an unrolled loop, it is assumed at the start of each iteration. Arguments may use `_index` in both cases. A loop with only `# using:` and no invariant is still unrolled.
- **A false lemma** gets `COUNTEREXAMPLE` with a real input. **An unprovable one** gets `UNPROVED`, which blocks the gate, and every `using:` line that names it is skipped with a note. An unproven claim is never assumed silently.

### Calls

A function may call other functions of the same file. verigate checks callees before callers:

- **Callee with a proved contract:** the call checks the callee's preconditions on the actual arguments (`refund` in the demo breaks one) and assumes its postconditions for the result. The callee's body is not re-analysed.
- **Callee without a contract, or whose contract is not fully proved** (`BOUNDED`, broken, or still unchecked in a cycle): its body is inlined, so the caller sees what it really does.
- **A proved contract that is too weak for a caller** (it promises `result >= 0` where the caller needs `result == 2 * x`): verigate notes that and inlines instead, so a vague contract never produces a false counterexample.

### Recursion

A recursive function proves its contract for every input when its docstring names a `decreases:` measure, an int expression over its parameters (or a list or bool, or several parts; see below):

```python
def streak_points(days: int) -> int:
    """
    pre: days >= 0
    decreases: days
    post: result == days * (days + 1) // 2
    """
    if days == 0:
        return 0
    return days + streak_points(days - 1)
```

While proving the function, each recursive call uses the function's own contract (its preconditions are checked, its postconditions assumed). That is the induction hypothesis, and it is sound because verigate also checks, at every recursive call, that the measure was non-negative on entry and is strictly smaller for the call. Together these also prove the recursion terminates.

- **Without `decreases:`**, verigate infers a measure. It tries each parameter on its own (ints as they are, lists by length, bools as 0/1); then, for direct recursion, the gaps its comparisons close (`if lo > hi` suggests `hi - lo`, `if i >= len(xs)` suggests `len(xs) - i`, using parameters only); then all parameters in order as a tuple (Dafny's default); for mutual recursion, the k-th parameter of every function in the cycle. A guess is kept only if the whole proof then goes through by induction, and it is checked exactly like a written measure, so a wrong guess can only fail. The note names the measure found (`sum_to(n - 1)` gives `n`, `contains(xs[1:], x)` gives `xs`, `f(a + 1, b - 1)` gives `b`, Ackermann gives `m, n`) so it can be written down. If none works (Collatz, whose termination is an open problem), recursion is inlined a few calls deep and the result is `BOUNDED`, with a note listing what was tried. Inference only runs when no function in the cycle has a written measure.
- **A measure that can be negative or does not fall**, or a contract too weak to serve as the induction hypothesis (`post: result >= n` for powers of two), is reported in a note, and verigate falls back to inlining. Neither ever becomes a counterexample against the code.
- **A recursive call that breaks the function's precondition** is a real `COUNTEREXAMPLE` (for example a base case that misses `n = 0`, so the recursion goes negative).
- **Mutual recursion** (functions that call each other in a cycle) works the same way when every function in the cycle that should use the others' contracts has a `decreases:` measure. At each call inside the cycle, the callee's measure on the arguments must be strictly below the caller's, so different functions may use different measures (`ping` with `2 * n + 1` calling `pong(n)` with `2 * n`). The members' proofs assume each other's contracts, so they stand or fall together: if one member's proof fails, every member that relied on it is checked again without it (bounded), with a note, before any caller outside the cycle may use their contracts. A cycle member without a measure is inlined.
- **Several parts, compared in order** (`decreases: m, n`): for recursion where no single number falls on every call. At the first part that changes, the new value must be smaller and the old one not negative; later parts may then grow. Ackermann's function proves this way: `ackermann(m, n - 1)` keeps `m` and lowers `n`, while `ackermann(m - 1, anything)` lowers `m`. The order of the parts matters (`n, m` fails, and the note names the call). Functions in one call cycle must use measures with the same number of parts. `# decreases:` on a loop takes several parts too (`# decreases: left, tries` for a retry loop over two counters).
- **Lists and bools as measures:** a list part counts by its length, so `decreases: xs` fits recursion on `xs[1:]` (`has_coupon` in the demo), and `decreases: xs, ys` fits code that consumes two lists in turn. A bool part counts False below True, for a function that recurses once on a normalized input (`decreases: raw`, recursing with `raw=False`). Both work in loop `# decreases:` too. Facts that relate the front of a list to the rest, such as `sum(xs) == xs[0] + sum(xs[1:])`, need a lemma (proved by induction on the length), named in a `using:` line.

## What it reports

| Verdict | Meaning | Blocks the gate |
| --- | --- | --- |
| `COUNTEREXAMPLE` | A concrete input breaks the contract, raises, or divides by zero | Yes |
| `VACUOUS` | The contract cannot fail: preconditions contradict, or the postcondition holds for any result | Yes |
| `SPEC_ERROR` / `ERROR` | A contract does not parse, or the function could not be run | Yes |
| `UNPROVED` | A lemma that verigate could not prove (it may be true, but it is unchecked) | Yes |
| `WEAK` | Edits that change behaviour still pass the contract (spec strength below `--min-strength`) | With `--strict` |
| `NO_SPEC` | No contract | With `--require-specs` |
| `TESTED` | Held on every generated input; not a proof | No |
| `BOUNDED` | Proved by Z3 for every input within stated limits: loops run at most N times, or lists have at most L items | No |
| `PROVED` | Holds for every valid input, proved by Z3 | No |

Output on the bundled demo (30 AI-style functions and lemmas, about 18 seconds; shortened):

```
FUNCTION        VERDICT         METHOD            STRENGTH  DETAIL
clamp           PROVED          Z3 proof          1.00      all 3 path(s) satisfy the contract
mean_floor      COUNTEREXAMPLE  Z3 proof          -         ZeroDivisionError: `count` can be 0 (gate)
                  counterexample: total=0, count=0
is_leap_year    COUNTEREXAMPLE  Z3 proof          -         violates post: result == (year % 4 == 0 and ...) (gate)
                  counterexample: year=400, returned=False
apply_discount  VACUOUS         Z3 proof          -         the postcondition holds for any return value (gate)
max_of_three    WEAK            Z3 proof          0.50      3 of 6 behaviour-changing edits still pass the contract
                  still passes: line 66: return a  ->  return a + 1
shipping_tier   VACUOUS         Z3 proof          -         the preconditions contradict each other (gate)
dedupe          TESTED          property testing  1.00      300 generated inputs satisfied the contract
running_max     COUNTEREXAMPLE  Z3 proof          -         violates post: result == max(xs) (gate)
                  counterexample: xs=[-1], returned=0
apply_fee       NO_SPEC         -                 -         no pre:/post: contract in the docstring
last_or_default PROVED          Z3 proof          1.00      all 1 path(s) satisfy the contract
linear_search   PROVED          Z3 + invariants   1.00      all 2 path(s) satisfy the contract (loops proved by invariant)
                  note: synthesized loop invariants `all(not (xs[j] == target) for j in range(_index))` (line 155), proved automatically; add them as `# invariant:` lines to make them explicit
binary_search   COUNTEREXAMPLE  Z3 proof          -         violates post: (result != -1) == (target in xs) (gate)
                  counterexample: xs=[5], target=5, returned=-1
total_cents     PROVED          Z3 + invariants   1.00      all 1 path(s) satisfy the contract (loops proved by invariant)
drain           PROVED          Z3 + invariants   1.00      all 1 path(s) satisfy the contract (loops proved by invariant)
loyalty_points  BOUNDED         Z3, loops <= 5    1.00      all 6 path(s) satisfy the contract when every loop runs at most 5 times
                  note: invariant `points == 3 * (i + 1)` (line 198) does not hold when the loop starts; checked the loops by unrolling instead
sorted_pairwise PROVED          lemma             -         holds for every input (proved by induction on len(xs))
find_slot       PROVED          Z3 + invariants   0.96      all 2 path(s) satisfy the contract (loops proved by invariant)
running_balance PROVED          Z3 + invariants   1.00      all 1 path(s) satisfy the contract (loops proved by invariant)
fee_for         PROVED          Z3 proof          0.85      all 2 path(s) satisfy the contract
charge          PROVED          Z3 proof          1.00      all 1 path(s) satisfy the contract
                  note: relied on the proved contract of `fee_for`
refund          COUNTEREXAMPLE  Z3 proof          -         call to `fee_for` on line 294 can break its precondition `amount >= 0` (gate)
                  counterexample: amount=1
streak_points   PROVED          Z3 + induction    1.00      all 2 path(s) satisfy the contract (recursion proved by induction on `days`)
first_player_turn  PROVED       Z3 + induction    1.00      all 2 path(s) satisfy the contract (mutual recursion with `second_player_turn` proved by induction on the measures)
retry_all          PROVED       Z3 + invariants   1.00      all 1 path(s) satisfy the contract (loops proved by invariant)
has_coupon         PROVED       Z3 + induction    1.00      all 3 path(s) satisfy the contract (recursion proved by induction on `codes`)
item_count         PROVED       Z3 + induction    1.00      all 2 path(s) satisfy the contract (recursion proved by induction on `items`)
                     note: inferred the measure `items`; add `decreases: items` to the docstring to make it explicit
seats_between      PROVED       Z3 + induction    1.00      all 2 path(s) satisfy the contract (recursion proved by induction on `last - first`)
items_shipped      PROVED       Z3 + invariants   1.00      all 1 path(s) satisfy the contract (loops proved by invariant)
                     note: strengthened the loop invariants with `0 <= left` (line 401), proved invariant automatically; add them as `# invariant:` lines to make them explicit
cheapest           PROVED       Z3 + invariants   1.00      all 1 path(s) satisfy the contract (loops proved by invariant)
                     note: synthesized loop invariants `_index == 0 or low == min(prices[:_index])`, `_index > 0 or low == prices[0]` (line 415), proved automatically; add them as `# invariant:` lines to make them explicit
```

## How it works

1. **Prove** (`verigate/prover.py`). Symbolic execution of a Python subset into Z3:
   - **Values:** `int`, `bool` and `list[int]`. A list is a Z3 integer array plus a length: appends and item writes are single array stores, a prefix slice reuses the array, and `sum`/`min`/`max` are one recursive function over (array, length). Code without loops is proved for lists of any length, and quantified list facts such as sortedness stay tractable for Z3. A slice remembers the array it reads from and where, and items, `in` and `all`/`any` over it are written on that array's own indices: Z3 matches quantifier instances syntactically, so `x in xs[1:]` stated as "some j in [1, len(xs)) has xs[j] == x" connects with facts about `xs[j]`, where the shifted form `xs[q + 1]` would not.
   - **Statements:** assignment (including `a, b = x, y` and `xs[i] = v` on local lists), `+=`, `.append` on local lists, `if`, `for` over a list or `range(...)`, `while`, `break`, `continue`, `return`, `raise`, `assert`.
   - **Expressions:** arithmetic with Python's floor-division and modulo semantics; comparisons; indexing (including negative) and slicing with Python's clamping; list `+`, `in`, `len`, `sum`, `min`, `max`; `all(...)` / `any(...)` over a generator.
   - **Errors found:** division by zero, `IndexError`, `max()` of an empty list, a reachable `raise`, and a missing `return`, each with a concrete input.
   - **Calls** to other functions of the same file: by the callee's contract when that contract is fully proved (preconditions checked at the call, postconditions assumed for the result), otherwise by inlining the callee's body on the actual arguments (nested at most 4 deep; deeper calls are cut off and reported as `BOUNDED`). A recursive call in a function with a `decreases:` measure uses the function's own contract instead, as the induction hypothesis (see Recursion above). Errors inside an inlined callee surface in the caller with a concrete input.
   - **Loops with invariants** are proved inductively: the invariant holds on entry; from any state where it holds and the loop continues, one more iteration keeps it (and lowers `decreases`); after the loop, only the invariant and the exit condition are assumed. Variables the body changes become fresh unknowns ("havoc"), so one check covers every iteration count.
   - **Loops without invariants** (or whose invariants fail) are unrolled up to `--loop-bound` iterations (default 5). Runs that would go further are cut off and recorded. If no valid input reaches a cut-off, the result is a full proof (`PROVED`); otherwise it is `BOUNDED`. Counterexamples are always real executions.
   - **Strategy order:** invariants, then unrolling, then (for list code Z3 cannot decide) the same two with lists capped at `--list-bound` items. The first decisive answer wins, and every fallback is noted in the report. A failure that only a summarized call result allows (the callee's contract may just be too weak) is never reported as a counterexample: verigate notes it and retries with the callees inlined.
   - **Solver robustness:** Z3's run time on quantified formulas varies a lot with its random seed (one invariant step took 2 s with one seed and 7 s with another). An undecided check is re-run with four seeds in parallel, each in its own Z3 context, and the first answer wins.
   - **Quantified list contracts** (sortedness, say) often leave Z3 undecided for lists of unbounded length. verigate then retries with lists capped at `--list-bound` items (default 8), with `all`/`any`/`in` expanded into finite formulas. A pass there is reported as `BOUNDED` and says so.
2. **Test** (`verigate/fuzz.py`). Anything outside that subset goes to Hypothesis property testing: sets, dicts, strings, floats, `sorted()`, functions that change a list argument in place, or Z3 timeouts that the bounded retry doesn't settle. Runs are derandomised so CI is reproducible.
3. **Check the contract** (`verigate/engine.py`, `verigate/mutate.py`):
   - *Vacuity*: Z3 proves whether the preconditions can be met and whether the postcondition depends on the result at all. In testing mode, wrong results are swapped in to see if the contract notices.
   - *Mutation strength*: single-point edits (operators, boundaries, constants, negated branches, off-by-one returns). An edit that changes behaviour but still passes shows a gap between the contract and the intent. In proof mode, Z3 decides which edits are truly equivalent, so they are not counted against the contract. An edit that makes a loop run past the bound on an input where the original finishes within it counts as caught (usually non-termination; occasionally a correct but much slower loop). In bounded-list mode, mutants are checked with lists of at most 4 items to keep the run fast.
   - *Underspecification*: Z3 looks for an input where a different result would also be accepted.

## CI

To gate your own repository, copy `examples/github-actions/verigate.yml` to `.github/workflows/` there. It checks the Python files a pull request changes and writes the Markdown report to the job summary. Locally: `verigate check --changed-since main`.

This repository's own CI (`.github/workflows/tests.yml`) runs the linter, the test suite and the demo on every push.

## Limits

- The prover handles a subset: no sets, dicts, strings, floats, classes, nested lists, or calls to functions outside the file. Code outside it falls back to testing, which can miss bugs (see `TESTED`).
- `BOUNDED` is not `PROVED`. A bug that only shows after more loop iterations or on longer lists is outside what was checked; raise `--loop-bound` / `--list-bound` for more coverage at the cost of time.
- Termination is proved only for `while` loops with a `# decreases:` annotation (and for `for` loops). An unannotated loop that runs past the bound is cut off, not reported as a hang.
- Z3 does not do induction on its own. A fact that needs it (adjacent-pair sortedness implies pairwise order) must be a lemma. verigate's induction is simple: one step at a time, one parameter or all lists together, with the other parameters held fixed. A lemma whose induction hypothesis needs strengthening or generalizing comes out `UNPROVED`; state a stronger lemma.
- Lemmas are used only where a `using:` line names them: at the function's entry, or at the loop states listed above. Z3 never searches for a lemma by itself.
- Quantified contracts are the slow part. Everything else in the demo checks in well under a second per function.
- Mutation strength is measured with unrolled loops, not invariants: equivalence checks need concrete return values.
- verigate imports the files it checks, so their top-level code runs. Run it in CI or a sandbox, not on untrusted code outside one.
- Mutation analysis in testing mode can mistake a rarely-different mutant for an equivalent one.
- Contracts are only as good as their author. verigate flags weak ones; it does not write them.

## Next steps

- Templates for nested loops and conditional sums (`if x > 0: total += x`), which need filtered sums the prover cannot state yet
- Contract suggestions from a model, checked by this gate before they are trusted
- TypeScript support through the same contract format
- PR comments listing each surviving edit as a suggested test

## Contributing

Issues and pull requests are welcome, especially:

- **Real-world examples:** AI-written functions where verigate gives a wrong or unhelpful verdict. A minimal reproduction in a test is the most useful form.
- **New synthesis templates** and loop patterns the prover should understand.
- **Unsupported Python** (sets, dicts, strings) that falls back to testing today.

Before opening a pull request, run `python -m pyflakes verigate tests` and `python -m pytest -q tests` (about two minutes). Every behaviour change should come with a test; a soundness change (anything that could turn a real bug into `PROVED`) needs a test showing the bug is still caught.

## License

MIT. See [LICENSE](LICENSE).
