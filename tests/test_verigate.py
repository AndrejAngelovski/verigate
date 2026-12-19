import ast
import itertools
import json
import textwrap
from pathlib import Path

import pytest
import z3

from verigate.cli import main
from verigate.engine import Options, check_paths
from verigate.prover import Prover, _list_of, py_floordiv, py_mod

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples" / "ai_generated.py"

EXPECTED = {
    "clamp": "PROVED",
    "mean_floor": "COUNTEREXAMPLE",
    "is_leap_year": "COUNTEREXAMPLE",
    "apply_discount": "VACUOUS",
    "max_of_three": "WEAK",
    "shipping_tier": "VACUOUS",
    "dedupe": "TESTED",
    "running_max": "COUNTEREXAMPLE",
    "apply_fee": "NO_SPEC",
    "last_or_default": "PROVED",
    "linear_search": "PROVED",
    "binary_search": "COUNTEREXAMPLE",
    "total_cents": "PROVED",
    "drain": "PROVED",
    "loyalty_points": "BOUNDED",
    "sorted_pairwise": "PROVED",
    "find_slot": "PROVED",
    "running_balance": "PROVED",
    "fee_for": "PROVED",
    "charge": "PROVED",
    "refund": "COUNTEREXAMPLE",
    "streak_points": "PROVED",
    "first_player_turn": "PROVED",
    "second_player_turn": "PROVED",
    "retry_all": "PROVED",
    "has_coupon": "PROVED",
    "item_count": "PROVED",
    "seats_between": "PROVED",
    "items_shipped": "PROVED",
    "cheapest": "PROVED",
}


def check_source(tmp_path, source: str, **opts):
    f = tmp_path / "mod.py"
    f.write_text(textwrap.dedent(source))
    return {r.function: r for r in check_paths([f], Options(**opts))}


@pytest.fixture(scope="module")
def example_reports():
    return {r.function: r for r in check_paths([EXAMPLES], Options())}


@pytest.mark.parametrize("name,verdict", EXPECTED.items())
def test_example_verdicts(example_reports, name, verdict):
    assert example_reports[name].verdict == verdict, example_reports[name].detail


def test_counterexamples_are_real(example_reports):
    import importlib.util

    spec = importlib.util.spec_from_file_location("ex", EXAMPLES)
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    year = example_reports["is_leap_year"].counterexample["year"]
    truth = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    assert ex.is_leap_year(year) != truth
    cx = example_reports["mean_floor"].counterexample
    with pytest.raises(ZeroDivisionError):
        ex.mean_floor(cx["total"], cx["count"])
    assert ex.running_max(example_reports["running_max"].counterexample["xs"]) != max(
        example_reports["running_max"].counterexample["xs"])


def test_floor_division_matches_python():
    a, b = z3.Ints("a b")
    for x, y in itertools.product(range(-7, 8), [-3, -2, -1, 1, 2, 3]):
        sub = [(a, z3.IntVal(x)), (b, z3.IntVal(y))]
        assert z3.simplify(z3.substitute(py_floordiv(a, b), *sub)).as_long() == x // y
        assert z3.simplify(z3.substitute(py_mod(a, b), *sub)).as_long() == x % y


def test_equivalent_mutants_are_not_counted_against_the_spec(example_reports):
    r = example_reports["clamp"]
    assert r.equivalent >= 1 and r.survived == 0 and r.strength == 1.0


def test_fixed_leap_year_is_proved(tmp_path):
    reports = check_source(tmp_path, '''
        def is_leap_year(year: int) -> bool:
            """
            pre: year > 0
            post: result == (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0))
            """
            return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    ''')
    assert reports["is_leap_year"].verdict == "PROVED"


def test_strong_spec_for_max_is_not_weak(tmp_path):
    reports = check_source(tmp_path, '''
        def max_of_three(a: int, b: int, c: int) -> int:
            """
            post: result >= a and result >= b and result >= c
            post: result == a or result == b or result == c
            """
            if a >= b and a >= c:
                return a
            if b >= c:
                return b
            return c
    ''')
    assert reports["max_of_three"].verdict == "PROVED"
    assert reports["max_of_three"].notes == []  # no other result is accepted


def test_vacuous_postcondition_found_by_testing(tmp_path):
    reports = check_source(tmp_path, '''
        def smallest_two(xs: list[int]) -> list[int]:
            """
            post: len(result) >= 0
            """
            return sorted(xs)[:2]
    ''')
    assert reports["smallest_two"].verdict == "VACUOUS"
    assert reports["smallest_two"].method == "property testing"  # sorted() is outside the prover


def test_vacuous_list_postcondition_proved(tmp_path):
    reports = check_source(tmp_path, '''
        def first_two(xs: list[int]) -> list[int]:
            """
            post: len(result) >= 0
            """
            return xs[:2]
    ''')
    assert reports["first_two"].verdict == "VACUOUS"
    assert reports["first_two"].method == "Z3 proof"


def test_raise_reachable_under_precondition(tmp_path):
    reports = check_source(tmp_path, '''
        def sign(x: int) -> int:
            """
            post: -1 <= result <= 1
            """
            if x == 0:
                raise ValueError("zero")
            return 1 if x > 0 else -1
    ''')
    assert reports["sign"].verdict == "COUNTEREXAMPLE"
    assert reports["sign"].counterexample == {"x": 0}


def test_missing_return_path(tmp_path):
    reports = check_source(tmp_path, '''
        def pick(flag: bool) -> int:
            """
            post: result >= 0
            """
            if flag:
                return 1
    ''')
    assert reports["pick"].verdict == "COUNTEREXAMPLE"
    assert "None" in reports["pick"].detail


def test_spec_syntax_error(tmp_path):
    reports = check_source(tmp_path, '''
        def f(x: int) -> int:
            """
            post: result >= = 0
            """
            return x
    ''')
    assert reports["f"].verdict == "SPEC_ERROR"


def test_gate_exit_codes_and_reports(tmp_path, capsys):
    good = tmp_path / "good.py"
    good.write_text(textwrap.dedent('''
        def inc(x: int) -> int:
            """
            post: result == x + 1
            """
            return x + 1
    '''))
    out = tmp_path / "r.json"
    md = tmp_path / "r.md"
    assert main(["check", str(good), "--json", str(out), "--markdown", str(md)]) == 0
    assert json.loads(out.read_text())["gate"] == "pass"
    assert "passed" in md.read_text()
    assert main(["check", str(EXAMPLES)]) == 1
    # WEAK only blocks in strict mode; NO_SPEC only with --require-specs
    weak = tmp_path / "weak.py"
    weak.write_text(textwrap.dedent('''
        def biggest(a: int, b: int) -> int:
            """
            post: result >= a and result >= b
            """
            return a if a >= b else b

        def no_contract(x: int) -> int:
            return x
    '''))
    assert main(["check", str(weak)]) == 0
    assert main(["check", str(weak), "--strict"]) == 1
    assert main(["check", str(weak), "--require-specs", "--min-strength", "0"]) == 1
    capsys.readouterr()


# ---------- lists and loops ----------

def test_list_bugs_are_found_by_the_prover(example_reports):
    for name in ("running_max", "binary_search"):
        assert example_reports[name].method == "Z3 proof", example_reports[name].notes
    assert example_reports["running_max"].counterexample["xs"] == [-1] or \
        max(example_reports["running_max"].counterexample["xs"]) < 0
    cx = example_reports["binary_search"].counterexample
    assert cx["target"] in cx["xs"] and cx["returned"] == -1


def test_slicing_matches_python():
    p = Prover(ast.parse("def f(): pass").body[0], [], [])
    solver = z3.Solver()
    solver.check()
    model = solver.model()
    for xs in ([], [7], [1, 2, 3, 4, 5]):
        for a, b in itertools.product(range(-7, 8), repeat=2):
            env = {"xs": _list_of([z3.IntVal(v) for v in xs]), "a": z3.IntVal(a), "b": z3.IntVal(b)}
            got = Prover._py(model, p.expr(ast.parse("xs[a:b]", mode="eval").body, env, True, []))
            assert got == xs[a:b], (xs, a, b)
            for src, want in (("xs[:b]", xs[:b]), ("xs[a:]", xs[a:])):
                got = Prover._py(model, p.expr(ast.parse(src, mode="eval").body, env, True, []))
                assert got == want, (src, xs, a, b)


def test_fixed_binary_search_is_bounded(tmp_path):
    reports = check_source(tmp_path, '''
        def binary_search(xs: list[int], target: int) -> int:
            """
            pre: all(xs[i] <= xs[i + 1] for i in range(len(xs) - 1))
            post: result == -1 or (0 <= result < len(xs) and xs[result] == target)
            post: (result != -1) == (target in xs)
            """
            lo, hi = 0, len(xs) - 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if xs[mid] == target:
                    return mid
                if xs[mid] < target:
                    lo = mid + 1
                else:
                    hi = mid - 1
            return -1
    ''')
    r = reports["binary_search"]
    assert r.verdict == "BOUNDED", (r.detail, r.notes)
    assert r.method.startswith("Z3")


def test_index_error_found(tmp_path):
    reports = check_source(tmp_path, '''
        def first(xs: list[int]) -> int:
            """
            post: result == xs[0]
            """
            return xs[0]
    ''')
    assert reports["first"].verdict == "COUNTEREXAMPLE"
    assert reports["first"].counterexample == {"xs": []}
    assert "IndexError" in reports["first"].detail


def test_concrete_range_loop_is_fully_proved(tmp_path):
    reports = check_source(tmp_path, '''
        def triple(x: int) -> int:
            """
            post: result == 3 * x
            """
            t = 0
            for _ in range(3):
                t += x
            return t
    ''')
    assert reports["triple"].verdict == "PROVED", reports["triple"].detail


def test_sum_loop_and_append(tmp_path):
    reports = check_source(tmp_path, '''
        def total(xs: list[int]) -> int:
            """
            post: result == sum(xs)
            """
            t = 0
            for x in xs:
                t += x
            return t

        def doubled(xs: list[int]) -> list[int]:
            """
            post: len(result) == len(xs)
            post: all(result[i] == 2 * xs[i] for i in range(len(xs)))
            """
            out = []
            for x in xs:
                out.append(2 * x)
            return out
    ''')
    # No invariants written: verigate synthesizes them, so both loops are proved for every length.
    for name in ("total", "doubled"):
        r = reports[name]
        assert r.verdict == "PROVED" and r.method == "Z3 + invariants", (name, r.detail, r.notes)
        assert any(n.startswith("synthesized loop invariants") for n in r.notes)
    assert any("`t == sum(xs[:_index])`" in n for n in reports["total"].notes)


def test_break_and_continue(tmp_path):
    reports = check_source(tmp_path, '''
        def first_negative(xs: list[int]) -> int:
            """
            post: result == -1 or (0 <= result < len(xs) and xs[result] < 0)
            post: all(xs[j] >= 0 for j in range(len(xs) if result == -1 else result))
            """
            found = -1
            i = 0
            while i < len(xs):
                if xs[i] < 0:
                    found = i
                    break
                i += 1
            return found

        def positive_sum(xs: list[int]) -> int:
            """
            post: result >= sum(xs)
            """
            t = 0
            for x in xs:
                if x <= 0:
                    continue
                t += x
            return t

        def positive_sum_buggy(xs: list[int]) -> int:
            """
            post: result >= sum(xs)
            """
            t = 0
            for x in xs:
                if x <= 0:
                    break
                t += x
            return t
    ''')
    assert reports["first_negative"].verdict == "BOUNDED", reports["first_negative"].detail
    assert reports["positive_sum"].method.startswith("Z3")
    assert reports["positive_sum"].verdict != "COUNTEREXAMPLE"
    assert reports["positive_sum_buggy"].verdict == "COUNTEREXAMPLE"
    assert reports["positive_sum_buggy"].method == "Z3 proof"


def test_mutating_an_argument_falls_back_to_testing(tmp_path):
    reports = check_source(tmp_path, '''
        def push_zero(xs: list[int]) -> int:
            """
            post: result >= 1
            """
            xs.append(0)
            return len(xs)
    ''')
    r = reports["push_zero"]
    assert r.method == "property testing"
    assert any("in place" in n for n in r.notes)


# ---------- loop invariants ----------

def test_invariants_give_full_proofs(tmp_path):
    reports = check_source(tmp_path, '''
        def linear_search(xs: list[int], target: int) -> bool:
            """
            post: result == (target in xs)
            """
            # invariant: all(xs[j] != target for j in range(_index))
            for x in xs:
                if x == target:
                    return True
            return False

        def total(xs: list[int]) -> int:
            """
            post: result == sum(xs)
            """
            t = 0
            # invariant: t == sum(xs[:_index])
            for x in xs:
                t += x
            return t

        def double_count(n: int) -> int:
            """
            pre: n >= 0
            post: result == 2 * n
            """
            c = 0
            # invariant: c == 2 * i
            for i in range(n):
                c += 2
            return c
    ''')
    for name in ("linear_search", "total", "double_count"):
        r = reports[name]
        assert r.verdict == "PROVED", (name, r.detail, r.notes)
        assert r.method == "Z3 + invariants"
        assert "loops proved by invariant" in r.detail


def test_decreases_proves_termination(tmp_path):
    reports = check_source(tmp_path, '''
        def count_down(n: int) -> int:
            """
            pre: n >= 0
            post: result == 0
            """
            k = n
            # invariant: k >= 0
            # decreases: k
            while k > 0:
                k -= 1
            return k

        def no_measure(n: int) -> int:
            """
            pre: n >= 0
            post: result == 0
            """
            k = n
            # invariant: k >= 0
            while k > 0:
                k -= 1
            return k

        def wrong_measure(n: int) -> int:
            """
            pre: n >= 0
            post: result == 0
            """
            k = n
            # invariant: k >= 0
            # decreases: n - k
            while k > 0:
                k -= 1
            return k
    ''')
    assert reports["count_down"].verdict == "PROVED"
    assert not any("termination" in n for n in reports["count_down"].notes)
    assert reports["no_measure"].verdict == "PROVED"
    # No `# decreases:` written: the measure `k` is inferred from the condition `k > 0`.
    assert any("inferred the measure `k` for the loop" in n for n in reports["no_measure"].notes)
    assert not any("termination of the while loop" in n for n in reports["no_measure"].notes)
    assert any("`n - k`" in n for n in reports["wrong_measure"].notes)  # negative or not decreasing
    assert reports["wrong_measure"].method != "Z3 + invariants"


def test_bad_invariants_fall_back_to_unrolling(tmp_path):
    reports = check_source(tmp_path, '''
        def not_preserved(n: int) -> int:
            """
            pre: n >= 0
            post: result == 2 * n
            """
            c = 0
            # invariant: c == i
            for i in range(n):
                c += 2
            return c

        def false_at_entry(n: int) -> int:
            """
            pre: n >= 0
            post: result == n
            """
            c = 0
            # invariant: c == i + 1
            for i in range(n):
                c += 1
            return c
    ''')
    a, b = reports["not_preserved"], reports["false_at_entry"]
    assert a.verdict == "BOUNDED" and any("not preserved" in n for n in a.notes)
    assert b.verdict == "BOUNDED" and any("does not hold when the loop starts" in n for n in b.notes)


def test_too_weak_invariant_is_not_a_code_counterexample(tmp_path):
    reports = check_source(tmp_path, '''
        def total(xs: list[int]) -> int:
            """
            post: result == sum(xs)
            """
            t = 0
            # invariant: _index >= 0
            for x in xs:
                t += x
            return t
    ''')
    r = reports["total"]
    assert r.verdict == "BOUNDED", (r.detail, r.notes)  # correct code: never a COUNTEREXAMPLE
    assert any("too weak" in n for n in r.notes)


def test_real_bug_still_found_with_invariant(tmp_path):
    reports = check_source(tmp_path, '''
        def total(xs: list[int]) -> int:
            """
            post: result == sum(xs)
            """
            t = 0
            # invariant: t == sum(xs[:_index])
            for x in xs:
                if x > 0:
                    t += x
            return t
    ''')
    r = reports["total"]
    assert r.verdict == "COUNTEREXAMPLE"
    xs = r.counterexample["xs"]
    assert sum(x for x in xs if x > 0) != sum(xs)  # a real failing input


def test_invariant_syntax_error(tmp_path):
    reports = check_source(tmp_path, '''
        def f(n: int) -> int:
            """
            post: result == n
            """
            c = 0
            # invariant: c ==
            for i in range(n):
                c += 1
            return c
    ''')
    assert reports["f"].verdict == "SPEC_ERROR"


def test_nested_generators(tmp_path):
    reports = check_source(tmp_path, '''
        def smallest(xs: list[int]) -> int:
            """
            pre: len(xs) > 0
            pre: all(xs[i] <= xs[j] for i in range(len(xs)) for j in range(i, len(xs)))
            post: all(result <= x for x in xs)
            """
            return xs[0]

        def smallest_wrong(xs: list[int]) -> int:
            """
            pre: len(xs) > 0
            pre: all(xs[i] <= xs[j] for i in range(len(xs)) for j in range(i, len(xs)))
            post: all(result <= x for x in xs)
            """
            return xs[-1]
    ''')
    assert reports["smallest"].verdict in ("PROVED", "BOUNDED"), reports["smallest"].notes
    r = reports["smallest_wrong"]
    assert r.verdict == "COUNTEREXAMPLE"
    xs = r.counterexample["xs"]
    assert xs == sorted(xs) and xs[-1] > xs[0]


def test_generator_contracts_work_in_property_testing(tmp_path):
    # Regression: contracts with generator expressions (all/any) that mention parameters used to
    # hit a NameError under eval() with separate locals, so testing mode misread them.
    reports = check_source(tmp_path, '''
        def unique(items: list[int]) -> list[int]:
            """
            post: all(x in items for x in result)
            post: all(x in result for x in items)
            post: all(result.count(x) == 1 for x in result)
            """
            return sorted(set(items))

        def unique_buggy(items: list[int]) -> list[int]:
            """
            post: all(x in items for x in result)
            post: all(result.count(x) == 1 for x in result)
            """
            return sorted(items)
    ''')
    assert reports["unique"].verdict == "TESTED", (reports["unique"].detail, reports["unique"].notes)
    r = reports["unique_buggy"]
    assert r.verdict == "COUNTEREXAMPLE"
    assert "count" in r.detail


def test_broken_postcondition_is_named(example_reports):
    assert example_reports["binary_search"].detail == "violates post: (result != -1) == (target in xs)"


# ---------- lists as arrays plus a length ----------

def test_concat_and_equality_match_python():
    p = Prover(ast.parse("def f(): pass").body[0], [], [])
    solver = z3.Solver()
    solver.check()
    model = solver.model()
    samples = ([], [7], [1, 2], [3, 1, 4, 1])
    for xs, ys in itertools.product(samples, repeat=2):
        env = {"xs": _list_of([z3.IntVal(v) for v in xs]), "ys": _list_of([z3.IntVal(v) for v in ys])}
        for src, want in (("xs + ys", xs + ys), ("xs[1:] + ys", xs[1:] + ys), ("ys + xs[:1]", ys + xs[:1])):
            assert Prover._py(model, p.expr(ast.parse(src, mode="eval").body, env, True, [])) == want, src
        eq = p.expr(ast.parse("xs == ys", mode="eval").body, env, True, [])
        s = z3.Solver()
        s.add(eq)
        assert (s.check() == z3.sat) == (xs == ys), (xs, ys)


def test_binary_search_proved_with_invariants(tmp_path):
    reports = check_source(tmp_path, '''
        def binary_search(xs: list[int], target: int) -> int:
            """
            pre: all(xs[i] <= xs[j] for i in range(len(xs)) for j in range(i, len(xs)))
            post: result == -1 or (0 <= result < len(xs) and xs[result] == target)
            post: (result != -1) == (target in xs)
            """
            lo, hi = 0, len(xs) - 1
            # invariant: 0 <= lo and hi < len(xs) and lo <= hi + 1
            # invariant: all(xs[j] != target for j in range(lo))
            # invariant: all(xs[j] != target for j in range(hi + 1, len(xs)))
            # decreases: hi - lo + 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if xs[mid] == target:
                    return mid
                if xs[mid] < target:
                    lo = mid + 1
                else:
                    hi = mid - 1
            return -1
    ''')
    r = reports["binary_search"]
    assert r.verdict == "PROVED", (r.detail, r.notes)
    assert r.method == "Z3 + invariants"  # no list bound: every length
    # `(lo + hi) // 1` is a correct (linear-scan) variant, so it may legitimately survive
    assert all("2  ->  1" in s for s in r.survivors), r.survivors


def test_list_building_loop_proved_with_invariant(tmp_path):
    reports = check_source(tmp_path, '''
        def doubled(xs: list[int]) -> list[int]:
            """
            post: len(result) == len(xs)
            post: all(result[i] == 2 * xs[i] for i in range(len(xs)))
            """
            out = []
            # invariant: len(out) == _index
            # invariant: all(out[i] == 2 * xs[i] for i in range(_index))
            for x in xs:
                out.append(2 * x)
            return out
    ''')
    r = reports["doubled"]
    assert r.verdict == "PROVED", (r.detail, r.notes)
    assert r.method == "Z3 + invariants"


# ---------- lemmas ----------

SORTED_PAIRWISE = '''
def sorted_pairwise(xs: list[int]) -> bool:
    """
    lemma
    pre: all(xs[i] <= xs[i + 1] for i in range(len(xs) - 1))
    post: all(xs[i] <= xs[j] for i in range(len(xs)) for j in range(i, len(xs)))
    """
    return True
'''


def test_lemma_proved_by_induction_and_used(tmp_path):
    reports = check_source(tmp_path, SORTED_PAIRWISE + '''
def binary_search(xs: list[int], target: int) -> int:
    """
    pre: all(xs[i] <= xs[i + 1] for i in range(len(xs) - 1))
    using: sorted_pairwise(xs)
    post: result == -1 or (0 <= result < len(xs) and xs[result] == target)
    post: (result != -1) == (target in xs)
    """
    lo, hi = 0, len(xs) - 1
    # invariant: 0 <= lo and hi < len(xs) and lo <= hi + 1
    # invariant: all(xs[j] != target for j in range(lo))
    # invariant: all(xs[j] != target for j in range(hi + 1, len(xs)))
    # decreases: hi - lo + 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if xs[mid] == target:
            return mid
        if xs[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
''')
    lemma = reports["sorted_pairwise"]
    assert lemma.verdict == "PROVED" and "induction on len(xs)" in lemma.detail
    r = reports["binary_search"]
    assert r.verdict == "PROVED", (r.detail, r.notes)
    assert r.method == "Z3 + invariants"


def test_false_lemma_has_a_real_counterexample(tmp_path):
    reports = check_source(tmp_path, '''
        def bad(xs: list[int]) -> bool:
            """
            lemma
            post: sum(xs) >= 0
            """
            return True
    ''')
    r = reports["bad"]
    assert r.verdict == "COUNTEREXAMPLE"
    assert sum(r.counterexample["xs"]) < 0


def test_unproved_lemma_blocks_the_gate_and_is_not_used(tmp_path, capsys):
    f = tmp_path / "mod.py"
    f.write_text(textwrap.dedent('''
        def fermat_five(n: int) -> bool:
            """
            lemma
            post: (n ** 5 - n) % 5 == 0
            """
            return True

        def fee(n: int) -> int:
            """
            using: fermat_five(n)
            post: result == n + 1
            """
            return n + 1
    '''))
    reports = {r.function: r for r in check_paths([f], Options())}
    assert reports["fermat_five"].verdict == "UNPROVED"
    assert reports["fee"].verdict == "PROVED"
    assert any("not proved" in n for n in reports["fee"].notes)
    assert main(["check", str(f)]) == 1  # an unproved claim fails the gate
    capsys.readouterr()


def test_simultaneous_induction_on_two_lists(tmp_path):
    reports = check_source(tmp_path, '''
        def sum_monotone(xs: list[int], ys: list[int]) -> bool:
            """
            lemma
            pre: len(xs) == len(ys)
            pre: all(xs[i] <= ys[i] for i in range(len(xs)))
            post: sum(xs) <= sum(ys)
            """
            return True

        def cheaper(xs: list[int], ys: list[int]) -> bool:
            """
            pre: len(xs) == len(ys)
            pre: all(xs[i] <= ys[i] for i in range(len(xs)))
            using: sum_monotone(xs, ys)
            post: result == True
            """
            return sum(xs) <= sum(ys)
    ''')
    assert "together" in reports["sum_monotone"].detail
    assert reports["sum_monotone"].verdict == "PROVED"
    assert reports["cheaper"].verdict == "PROVED", reports["cheaper"].notes


def test_lemma_may_use_only_lemmas_above_it(tmp_path):
    reports = check_source(tmp_path, '''
        def first(xs: list[int]) -> bool:
            """
            lemma
            using: second(xs)
            post: len(xs) >= 0
            """
            return True

        def second(xs: list[int]) -> bool:
            """
            lemma
            post: len(xs) >= 0
            """
            return True
    ''')
    assert any("defined above" in n for n in reports["first"].notes)
    assert reports["second"].verdict == "PROVED"


def test_using_must_call_a_lemma(tmp_path):
    reports = check_source(tmp_path, '''
        def f(x: int) -> int:
            """
            using: x > 0
            post: result == x
            """
            return x
    ''')
    assert reports["f"].verdict == "SPEC_ERROR"


# ---------- `# using:` on loops ----------

RUNNING_BALANCE = '''
def {name}(deposits: list[int]) -> list[int]:
    """
    pre: all(d >= 0 for d in deposits)
    post: len(result) == len(deposits)
    post: all(result[i] == sum(deposits[:i + 1]) for i in range(len(result)))
    post: all(result[i] <= result[j] for i in range(len(result)) for j in range(i, len(result)))
    """
    balances = []
    balance = 0
    # invariant: len(balances) == _index
    # invariant: balance >= 0
    # invariant: balance == sum(deposits[:_index])
    # invariant: all(balances[i] == sum(deposits[:i + 1]) for i in range(_index))
    # invariant: _index == 0 or balances[_index - 1] == balance
    # invariant: all(balances[i] <= balances[i + 1] for i in range(len(balances) - 1))
    {using}
    for d in deposits:
        balance += d
        balances.append(balance)
    return balances
'''


def test_loop_lemma_applies_to_loop_state(tmp_path):
    reports = check_source(tmp_path, SORTED_PAIRWISE
                           + RUNNING_BALANCE.format(name="with_lemma", using="# using: sorted_pairwise(balances)")
                           + RUNNING_BALANCE.format(name="without_lemma", using=""))
    r = reports["with_lemma"]
    assert r.verdict == "PROVED", (r.detail, r.notes)
    assert r.method == "Z3 + invariants"
    # Without the lemma the post (pairwise order of the list the loop builds) needs induction.
    assert reports["without_lemma"].verdict == "BOUNDED"


def test_loop_using_of_unknown_lemma_is_skipped_with_a_note(tmp_path):
    reports = check_source(tmp_path, RUNNING_BALANCE.format(name="f", using="# using: no_such_lemma(balances)"))
    assert any("loop on line" in n and "no_such_lemma" in n for n in reports["f"].notes)
    assert reports["f"].verdict == "BOUNDED"


def test_loop_using_without_invariants_stays_unrolled(tmp_path):
    reports = check_source(tmp_path, '''
        def nonnegative_sum(xs: list[int]) -> bool:
            """
            lemma
            pre: all(x >= 0 for x in xs)
            post: sum(xs) >= 0
            """
            return True

        def positive_total(xs: list[int]) -> int:
            """
            pre: all(x >= 0 for x in xs)
            post: result >= 0
            post: result == sum(xs)
            """
            t = 0
            # using: nonnegative_sum(xs[:_index])
            for x in xs:
                t = t + x  # not `+=`: no synthesis template matches, so the loop stays unrolled
            return t
    ''')
    r = reports["positive_total"]
    assert r.verdict == "BOUNDED", (r.detail, r.notes)  # `_index` resolves when unrolled too
    assert r.method.startswith("Z3")


def test_loop_using_must_call_a_lemma(tmp_path):
    reports = check_source(tmp_path, '''
        def f(n: int) -> int:
            """
            post: result == n
            """
            c = 0
            # using: n > 0
            for i in range(n):
                c += 1
            return c
    ''')
    assert reports["f"].verdict == "SPEC_ERROR"


# ---------- calls to other functions ----------

FEE_FOR = '''
def fee_for(amount: int) -> int:
    """
    pre: amount >= 0
    post: 0 <= result <= amount
    post: amount == 0 or result >= 1
    """
    if amount == 0:
        return 0
    return max(1, amount // 50)
'''


def test_call_uses_a_proved_contract(tmp_path):
    reports = check_source(tmp_path, FEE_FOR + '''
def charge(amount: int) -> int:
    """
    pre: amount >= 0
    post: amount <= result <= 2 * amount
    """
    return amount + fee_for(amount)
''')
    r = reports["charge"]
    assert r.verdict == "PROVED", (r.detail, r.notes)
    assert any("proved contract of `fee_for`" in n for n in r.notes)


def test_call_breaking_a_precondition(tmp_path):
    reports = check_source(tmp_path, FEE_FOR + '''
def refund(amount: int) -> int:
    """
    pre: amount >= 0
    post: result <= amount
    """
    return amount - fee_for(-amount)
''')
    r = reports["refund"]
    assert r.verdict == "COUNTEREXAMPLE"
    assert "precondition `amount >= 0`" in r.detail and r.counterexample["amount"] > 0


def test_helper_without_contract_is_inlined(tmp_path):
    reports = check_source(tmp_path, '''
        def cents(euros: int) -> int:
            return euros * 100

        def price_in_cents(euros: int) -> int:
            """
            post: result == 100 * euros
            """
            return cents(euros)
    ''')
    assert reports["price_in_cents"].verdict == "PROVED"
    assert any("inlined `cents`" in n for n in reports["price_in_cents"].notes)


def test_too_weak_callee_contract_falls_back_to_inlining(tmp_path):
    reports = check_source(tmp_path, '''
        def double(x: int) -> int:
            """
            pre: x >= 0
            post: result >= 0
            """
            return 2 * x

        def quadruple(x: int) -> int:
            """
            pre: x >= 0
            post: result == 4 * x
            """
            return double(double(x))
    ''')
    r = reports["quadruple"]
    assert r.verdict == "PROVED"  # never a COUNTEREXAMPLE because the callee's contract is vague
    assert any("too weak" in n for n in r.notes)


def test_broken_callee_is_not_trusted(tmp_path):
    reports = check_source(tmp_path, '''
        def buggy_abs(x: int) -> int:
            """
            post: result >= 0
            """
            if x < -5:
                return -x
            return x

        def distance(a: int, b: int) -> int:
            """
            post: result >= 0
            """
            return buggy_abs(a - b)
    ''')
    r = reports["distance"]
    assert r.verdict == "COUNTEREXAMPLE"
    a, b = r.counterexample["a"], r.counterexample["b"]
    assert -5 <= a - b < 0  # a real failing input: buggy_abs returns a - b itself


def test_errors_inside_an_inlined_callee_surface(tmp_path):
    reports = check_source(tmp_path, '''
        def per_item(total: int, count: int) -> int:
            return total // count

        def average_price(total: int, count: int) -> int:
            """
            pre: count >= 0
            post: True or result == 0
            """
            return per_item(total, count)
    ''')
    r = reports["average_price"]
    assert r.verdict == "COUNTEREXAMPLE" and "ZeroDivisionError" in r.detail
    assert r.counterexample["count"] == 0


COLLATZ = '''
def collatz_steps(n: int) -> int:
    """
    pre: n >= 1
    post: result >= 0
    post: n == 1 or result >= 1
    """
    if n == 1:
        return 0
    if n % 2 == 0:
        return 1 + collatz_steps(n // 2)
    return 1 + collatz_steps(3 * n + 1)
'''


def test_recursion_is_bounded(tmp_path):
    # No measure is known for Collatz (its termination is an open problem), so none is inferred.
    r = check_source(tmp_path, COLLATZ)["collatz_steps"]
    assert r.verdict in ("BOUNDED", "WEAK"), (r.detail, r.notes)
    assert r.method == "Z3, calls <= 4 deep"


def test_callees_are_checked_before_callers(tmp_path):
    reports = check_source(tmp_path, '''
        def charge(amount: int) -> int:
            """
            pre: amount >= 0
            post: result >= amount
            """
            return amount + fee(amount)

        def fee(amount: int) -> int:
            """
            pre: amount >= 0
            post: result >= 0
            """
            return amount // 50
    ''')
    assert any("proved contract of `fee`" in n for n in reports["charge"].notes)
    assert list(reports) == ["charge", "fee"]  # reports keep the file's order


# ---------- recursion with `decreases:` ----------

def test_recursion_proved_by_induction(tmp_path):
    reports = check_source(tmp_path, '''
        def sum_to(n: int) -> int:
            """
            pre: n >= 0
            decreases: n
            post: result == n * (n + 1) // 2
            """
            if n == 0:
                return 0
            return n + sum_to(n - 1)

        def gcd(a: int, b: int) -> int:
            """
            pre: a >= 0 and b >= 0
            decreases: b
            post: result >= 0
            """
            if b == 0:
                return a
            return gcd(b, a % b)
    ''')
    for name, measure in (("sum_to", "n"), ("gcd", "b")):
        r = reports[name]
        assert r.verdict in ("PROVED", "WEAK"), (name, r.detail, r.notes)
        assert r.method == "Z3 + induction"
        assert r.contract_proved
    assert "induction on `n`" in reports["sum_to"].detail


def test_recursion_without_measure_is_bounded_with_a_hint(tmp_path):
    r = check_source(tmp_path, COLLATZ)["collatz_steps"]
    hint = [n for n in r.notes if "add a `decreases:` line" in n]
    assert hint and "no measure found among `n`" in hint[0]


def test_bad_measure_falls_back(tmp_path):
    reports = check_source(tmp_path, '''
        def grows(n: int) -> int:
            """
            pre: n >= 0
            decreases: n
            post: result == n
            """
            if n == 0:
                return 0
            return 1 + grows(n - 1) + 0 * grows(n - 1)

        def negative_measure(n: int) -> int:
            """
            pre: n >= 0
            decreases: 100 - n
            post: result == n
            """
            if n == 0:
                return 0
            return 1 + negative_measure(n - 1)

        def no_progress(n: int) -> int:
            """
            pre: n >= 0
            decreases: n
            post: result == 0
            """
            if n <= 1:
                return 0
            return no_progress(n)
    ''')
    assert reports["grows"].method == "Z3 + induction"  # two calls, both decreasing: fine
    assert any("can be negative" in n for n in reports["negative_measure"].notes)
    assert reports["negative_measure"].verdict == "BOUNDED"
    r = reports["no_progress"]
    assert any("does not decrease" in n for n in r.notes)
    assert r.verdict != "PROVED"


def test_too_weak_contract_as_induction_hypothesis(tmp_path):
    reports = check_source(tmp_path, '''
        def power_of_two(n: int) -> int:
            """
            pre: n >= 0
            decreases: n
            post: result >= n
            """
            if n == 0:
                return 1
            return 2 * power_of_two(n - 1)
    ''')
    r = reports["power_of_two"]
    assert r.verdict != "COUNTEREXAMPLE"  # the code is fine; only the hypothesis is weak
    assert any("induction does not go through" in n for n in r.notes)


def test_recursive_call_breaking_its_precondition(tmp_path):
    reports = check_source(tmp_path, '''
        def power_of_two(n: int) -> int:
            """
            pre: n >= 0
            decreases: n
            post: result >= 1
            """
            if n == 1:
                return 2
            return 2 * power_of_two(n - 1)
    ''')
    r = reports["power_of_two"]
    assert r.verdict == "COUNTEREXAMPLE"
    assert r.counterexample["n"] == 0 and "precondition" in r.detail


def test_caller_uses_a_contract_proved_by_induction(tmp_path):
    reports = check_source(tmp_path, '''
        def sum_to(n: int) -> int:
            """
            pre: n >= 0
            decreases: n
            post: result == n * (n + 1) // 2
            """
            if n == 0:
                return 0
            return n + sum_to(n - 1)

        def triangle_area_units(n: int) -> int:
            """
            pre: n >= 1
            post: result >= n
            """
            return sum_to(n)
    ''')
    r = reports["triangle_area_units"]
    assert r.contract_proved, (r.detail, r.notes)  # its own (loose) contract may score WEAK
    assert any("proved contract of `sum_to`" in n for n in r.notes)


# ---------- mutual recursion ----------

def test_mutual_recursion_proved_jointly(tmp_path):
    reports = check_source(tmp_path, '''
        def is_even(n: int) -> bool:
            """
            pre: n >= 0
            decreases: n
            post: result == (n % 2 == 0)
            """
            if n == 0:
                return True
            return is_odd(n - 1)

        def is_odd(n: int) -> bool:
            """
            pre: n >= 0
            decreases: n
            post: result == (n % 2 == 1)
            """
            if n == 0:
                return False
            return is_even(n - 1)

        def parity(n: int) -> int:
            """
            pre: n >= 0
            post: result == n % 2
            """
            return 0 if is_even(n) else 1
    ''')
    for name, other in (("is_even", "is_odd"), ("is_odd", "is_even")):
        r = reports[name]
        assert r.verdict == "PROVED", (name, r.detail, r.notes)
        assert f"mutual recursion with `{other}`" in r.detail
    assert any("proved contract of `is_even`" in n for n in reports["parity"].notes)


def test_mutual_recursion_with_different_measures(tmp_path):
    reports = check_source(tmp_path, '''
        def ping(n: int) -> int:
            """
            pre: n >= 0
            decreases: 2 * n + 1
            post: result == 0
            """
            if n == 0:
                return 0
            return pong(n)

        def pong(n: int) -> int:
            """
            pre: n >= 1
            decreases: 2 * n
            post: result == 0
            """
            return ping(n - 1)
    ''')
    assert reports["ping"].verdict == "PROVED"
    assert reports["pong"].verdict == "PROVED"


def test_measure_must_fall_across_the_cycle(tmp_path):
    reports = check_source(tmp_path, '''
        def ping(n: int) -> int:
            """
            pre: n >= 0
            decreases: n
            post: result == 0
            """
            if n == 0:
                return 0
            return pong(n)

        def pong(n: int) -> int:
            """
            pre: n >= 1
            decreases: n
            post: result == 0
            """
            return ping(n - 1)
    ''')
    r = reports["ping"]
    assert any("does not decrease the measure" in n for n in r.notes)
    assert r.verdict == "BOUNDED"


def test_a_broken_member_invalidates_proofs_that_relied_on_it(tmp_path):
    reports = check_source(tmp_path, '''
        def even_bad(n: int) -> bool:
            """
            pre: n >= 0
            decreases: n
            post: result == (n % 2 == 0)
            """
            if n == 0:
                return True
            return odd_bad(n - 1)

        def odd_bad(n: int) -> bool:
            """
            pre: n >= 0
            decreases: n
            post: result == (n % 2 == 1)
            """
            if n == 0:
                return True
            return even_bad(n - 1)
    ''')
    assert reports["odd_bad"].verdict == "COUNTEREXAMPLE"
    assert reports["odd_bad"].counterexample["n"] == 0
    r = reports["even_bad"]
    assert r.verdict != "PROVED"  # its proof assumed odd_bad's contract, which is false
    assert any("not used" in n for n in r.notes) or r.verdict == "COUNTEREXAMPLE"
    if r.verdict == "COUNTEREXAMPLE":
        assert r.counterexample["n"] % 2 == 1  # a real failing input: odd n reaches odd_bad(0)


def test_call_cycles_are_found():
    from verigate.engine import _call_cycles
    from verigate.spec import Target, Spec

    def t(name, src):
        return Target(Path("x.py"), name, 1, ast.parse(textwrap.dedent(src)).body[0], Spec(), None)

    fs = [t("a", "def a():\n    return b()"), t("b", "def b():\n    return a() + c()"),
          t("c", "def c():\n    return c()"), t("d", "def d():\n    return 1")]
    cycles = _call_cycles(fs)
    assert cycles["a"] == cycles["b"] == {"a", "b"}
    assert cycles["c"] == {"c"} and cycles["d"] == {"d"}


# ---------- lexicographic measures ----------

ACKERMANN = '''
def ackermann(m: int, n: int) -> int:
    """
    pre: m >= 0 and n >= 0
    decreases: {measure}
    post: result >= n + 1
    """
    if m == 0:
        return n + 1
    if n == 0:
        return ackermann(m - 1, 1)
    return ackermann(m - 1, ackermann(m, n - 1))
'''


def test_lexicographic_measure_proves_ackermann(tmp_path):
    r = check_source(tmp_path, ACKERMANN.format(measure="m, n"))["ackermann"]
    assert r.method == "Z3 + induction", (r.detail, r.notes)
    assert r.contract_proved
    assert "(lexicographic)" in r.detail or any("(lexicographic)" in n for n in r.notes)


def test_lexicographic_order_matters(tmp_path):
    r = check_source(tmp_path, ACKERMANN.format(measure="n, m"))["ackermann"]
    assert not r.method.startswith("Z3 + induction")
    assert any("lexicographic order" in n and "does not decrease" in n for n in r.notes)


def test_falls_is_the_lexicographic_order():
    from verigate.prover import _falls
    a1, a2, b1, b2 = z3.Ints("a1 a2 b1 b2")
    for new, old in itertools.product(itertools.product(range(-1, 3), repeat=2), repeat=2):
        want = next(((n < o and o >= 0) for n, o in zip(new, old) if n != o), False)
        got = z3.simplify(z3.substitute(_falls([a1, a2], [b1, b2]), (a1, z3.IntVal(new[0])), (a2, z3.IntVal(new[1])),
                                        (b1, z3.IntVal(old[0])), (b2, z3.IntVal(old[1]))))
        assert z3.is_true(got) == want, (new, old)


def test_lexicographic_loop_measure(tmp_path):
    reports = check_source(tmp_path, '''
        def drain_grid(rows: int, cols: int) -> int:
            """
            pre: rows >= 0 and cols >= 0
            post: result == 0
            """
            r, c = rows, cols
            # invariant: r >= 0 and 0 <= c <= cols
            # decreases: r, c
            while r > 0:
                if c > 0:
                    c -= 1
                else:
                    r -= 1
                    c = cols
            return r
    ''')
    r = reports["drain_grid"]
    assert r.verdict == "PROVED", (r.detail, r.notes)
    assert not any("termination" in n for n in r.notes)


def test_mutual_measures_must_have_the_same_length(tmp_path):
    reports = check_source(tmp_path, '''
        def walk_a(n: int) -> int:
            """
            pre: n >= 0
            decreases: n
            post: result == 0
            """
            if n == 0:
                return 0
            return walk_b(n - 1)

        def walk_b(n: int) -> int:
            """
            pre: n >= 0
            decreases: n, 0
            post: result == 0
            """
            return walk_a(n)
    ''')
    assert any("different lengths" in n for n in reports["walk_a"].notes)
    assert reports["walk_a"].verdict == "BOUNDED"


# ---------- list and bool measures ----------

def test_list_measure_proves_tail_recursion(tmp_path):
    reports = check_source(tmp_path, '''
        def contains(xs: list[int], x: int) -> bool:
            """
            decreases: xs
            post: result == (x in xs)
            """
            if len(xs) == 0:
                return False
            if xs[0] == x:
                return True
            return contains(xs[1:], x)

        def merge_count(xs: list[int], ys: list[int]) -> int:
            """
            decreases: xs, ys
            post: result == len(xs) + len(ys)
            """
            if len(xs) > 0:
                return 1 + merge_count(xs[1:], ys)
            if len(ys) > 0:
                return 1 + merge_count(xs, ys[1:])
            return 0
    ''')
    for name in ("contains", "merge_count"):
        r = reports[name]
        assert r.verdict == "PROVED", (name, r.detail, r.notes)
        assert r.method == "Z3 + induction"


def test_front_split_lemma_and_list_recursion(tmp_path):
    reports = check_source(tmp_path, '''
        def sum_front(xs: list[int]) -> bool:
            """
            lemma
            pre: len(xs) > 0
            post: sum(xs) == xs[0] + sum(xs[1:])
            """
            return True

        def total(xs: list[int]) -> int:
            """
            using: sum_front(xs)
            decreases: xs
            post: result == sum(xs)
            """
            if len(xs) == 0:
                return 0
            return xs[0] + total(xs[1:])
    ''')
    assert reports["sum_front"].verdict == "PROVED"
    assert reports["total"].verdict == "PROVED", (reports["total"].detail, reports["total"].notes)


def test_bool_measure(tmp_path):
    reports = check_source(tmp_path, '''
        def magnitude(x: int, raw: bool) -> int:
            """
            decreases: raw
            post: result >= 0
            post: result == x or result == -x
            """
            if raw:
                return magnitude(abs(x), False)
            if x < 0:
                return -x
            return x
    ''')
    r = reports["magnitude"]
    assert r.verdict == "PROVED" and "induction on `raw`" in r.detail


def test_list_measure_that_grows_is_rejected(tmp_path):
    reports = check_source(tmp_path, '''
        def pad(xs: list[int]) -> int:
            """
            decreases: xs
            post: result == 0
            """
            if len(xs) > 2:
                return 0
            return pad(xs + [0])
    ''')
    assert any("does not decrease `xs`" in n for n in reports["pad"].notes)


def test_nested_slices_match_python():
    p = Prover(ast.parse("def f(): pass").body[0], [], [])
    solver = z3.Solver()
    solver.check()
    model = solver.model()
    for xs in ([], [4], [1, 2, 3, 4, 5, 6]):
        env = {"xs": _list_of([z3.IntVal(v) for v in xs])}
        for a, b in itertools.product(range(-3, 4), repeat=2):
            src = f"xs[{a}:][{b}:]"
            got = Prover._py(model, p.expr(ast.parse(src, mode="eval").body, env, True, []))
            assert got == xs[a:][b:], (src, xs)
            got = Prover._py(model, p.expr(ast.parse(f"xs[{a}:][:{b}][1:]", mode="eval").body, env, True, []))
            assert got == xs[a:][:b][1:], (xs, a, b)


# ---------- inferred measures ----------

def test_measures_are_inferred(tmp_path):
    reports = check_source(tmp_path, '''
        def sum_to(n: int) -> int:
            """
            pre: n >= 0
            post: result == n * (n + 1) // 2
            """
            if n == 0:
                return 0
            return n + sum_to(n - 1)

        def contains(xs: list[int], x: int) -> bool:
            """
            post: result == (x in xs)
            """
            if len(xs) == 0:
                return False
            if xs[0] == x:
                return True
            return contains(xs[1:], x)

        def second_counts(a: int, b: int) -> int:
            """
            pre: a >= 0 and b >= 0
            post: result == 0
            """
            if b == 0:
                return 0
            return second_counts(a + 1, b - 1)
    ''')
    for name, measure in (("sum_to", "n"), ("contains", "xs"), ("second_counts", "b")):
        r = reports[name]
        assert r.verdict == "PROVED", (name, r.detail, r.notes)
        assert any(f"inferred the measure `{measure}`" in n for n in r.notes), (name, r.notes)


def test_inferred_lexicographic_and_mutual_measures(tmp_path):
    reports = check_source(tmp_path, ACKERMANN.replace("    decreases: {measure}\n", "") + '''
def is_even(n: int) -> bool:
    """
    pre: n >= 0
    post: result == (n % 2 == 0)
    """
    if n == 0:
        return True
    return is_odd(n - 1)


def is_odd(n: int) -> bool:
    """
    pre: n >= 0
    post: result == (n % 2 == 1)
    """
    if n == 0:
        return False
    return is_even(n - 1)
''')
    assert reports["ackermann"].method == "Z3 + induction"
    assert any("inferred the measure `m, n`" in n for n in reports["ackermann"].notes)
    for name in ("is_even", "is_odd"):
        assert reports[name].verdict == "PROVED", (name, reports[name].notes)
        assert "mutual recursion" in reports[name].detail


def test_written_measure_is_not_replaced(tmp_path):
    r = check_source(tmp_path, ACKERMANN.format(measure="n, m"))["ackermann"]
    assert not any("inferred" in n for n in r.notes)  # a wrong written measure is reported, not swapped
    assert any("does not decrease" in n for n in r.notes)


def test_measure_candidates():
    from verigate.engine import _measure_candidates
    from verigate.spec import Spec, Target

    def t(src):
        node = ast.parse(textwrap.dedent(src)).body[0]
        return Target(Path("x.py"), node.name, 1, node, Spec(), None)

    f = t("def f(a: int, xs: list[int], s: str, flag: bool) -> int:\n    return 0")
    assert _measure_candidates([f]) == [{"f": "a"}, {"f": "xs"}, {"f": "flag"}, {"f": "a, xs, flag"}]
    g, h = t("def g(n: int) -> int:\n    return 0"), t("def h(n: int, m: int) -> int:\n    return 0")
    assert _measure_candidates([g, h]) == [{"g": "n", "h": "n"}]  # counts differ: no tuple guess


# ---------- inferred expression measures ----------

def test_gap_measures():
    from verigate.engine import _gap_measures
    tree = ast.parse("if lo > hi: pass\nwhile i < len(xs): pass\nif n != 0: pass\nif 1 < 2: pass")
    gaps = _gap_measures(tree.body)
    assert gaps[:2] == ["hi - lo", "lo - hi"]
    assert "len(xs) - i" in gaps and "n" in gaps and "-n" in gaps
    assert not any(g in ("2 - 1", "1 - 2") for g in gaps)  # constants on both sides: no candidate
    assert _gap_measures(tree.body, allowed={"lo", "hi"}) == ["hi - lo", "lo - hi"]


def test_recursion_gap_measure_is_inferred(tmp_path):
    reports = check_source(tmp_path, '''
        def count_between(lo: int, hi: int) -> int:
            """
            post: result == max(0, hi - lo + 1)
            """
            if lo > hi:
                return 0
            return 1 + count_between(lo + 1, hi)

        def index_of(xs: list[int], x: int, i: int) -> int:
            """
            pre: 0 <= i <= len(xs)
            post: result == -1 or (i <= result < len(xs) and xs[result] == x)
            """
            if i >= len(xs):
                return -1
            if xs[i] == x:
                return i
            return index_of(xs, x, i + 1)
    ''')
    for name, measure in (("count_between", "hi - lo"), ("index_of", "len(xs) - i")):
        r = reports[name]
        assert r.contract_proved and r.method == "Z3 + induction", (name, r.detail, r.notes)
        assert any(f"inferred the measure `{measure}`" in n for n in r.notes), (name, r.notes)


def test_loop_measure_is_inferred(tmp_path):
    reports = check_source(tmp_path, '''
        def binary_search(xs: list[int], target: int) -> int:
            """
            pre: all(xs[i] <= xs[j] for i in range(len(xs)) for j in range(i, len(xs)))
            post: result == -1 or (0 <= result < len(xs) and xs[result] == target)
            post: (result != -1) == (target in xs)
            """
            lo, hi = 0, len(xs) - 1
            # invariant: 0 <= lo and hi < len(xs) and lo <= hi + 1
            # invariant: all(xs[j] != target for j in range(lo))
            # invariant: all(xs[j] != target for j in range(hi + 1, len(xs)))
            while lo <= hi:
                mid = (lo + hi) // 2
                if xs[mid] == target:
                    return mid
                if xs[mid] < target:
                    lo = mid + 1
                else:
                    hi = mid - 1
            return -1

        def collatz_loop(n: int) -> int:
            """
            pre: n >= 1
            post: result == 1
            """
            # invariant: n >= 1
            while n != 1:
                if n % 2 == 0:
                    n = n // 2
                else:
                    n = 3 * n + 1
            return n
    ''')
    r = reports["binary_search"]
    assert r.verdict == "PROVED", (r.detail, r.notes)
    assert any("inferred the measure `hi - lo` for the loop" in n for n in r.notes)
    assert not any("termination" in n for n in r.notes)
    s = reports["collatz_loop"]  # no measure exists that anyone knows of
    assert any("no measure found for the loop" in n for n in s.notes), s.notes
    assert any("termination of the while loop" in n for n in s.notes)


# ---------- automatic invariant strengthening (Houdini) ----------

def test_weak_invariant_is_strengthened(tmp_path):
    reports = check_source(tmp_path, '''
        def countdown_total(n: int) -> int:
            """
            pre: n >= 0
            post: result == n
            """
            total = 0
            i = n
            # invariant: total + i == n
            # decreases: i
            while i > 0:
                total += 1
                i -= 1
            return total
    ''')
    r = reports["countdown_total"]
    assert r.verdict == "PROVED" and r.method == "Z3 + invariants", (r.detail, r.notes)
    assert any(n.startswith("strengthened") and "`0 <= i`" in n for n in r.notes), r.notes


def test_strengthening_lets_a_measure_be_inferred(tmp_path):
    reports = check_source(tmp_path, '''
        def spin(n: int) -> int:
            """
            pre: n >= 0
            post: result == n
            """
            k = 0
            # invariant: 0 <= k
            while k != n:
                k = k + 1
            return k
    ''')
    r = reports["spin"]
    assert any("inferred the measure `n - k`" in n for n in r.notes), r.notes
    assert any(n.startswith("strengthened") and "`k <= n`" in n for n in r.notes), r.notes
    assert not any("termination" in n for n in r.notes)


def test_strengthening_never_hides_a_bug(tmp_path):
    reports = check_source(tmp_path, '''
        def countdown_total(n: int) -> int:
            """
            pre: n >= 0
            post: result == n
            """
            total = 0
            i = n
            # invariant: total + i == n
            # decreases: i
            while i > 0:
                total += 2
                i -= 1
            return total
    ''')
    r = reports["countdown_total"]
    assert r.verdict == "COUNTEREXAMPLE"  # the written invariant is broken; no guess can fix that
    assert r.counterexample["n"] >= 1


def test_invariant_candidates():
    from verigate.engine import _invariant_candidates
    from verigate.spec import LoopSpec, Spec, Target
    src = textwrap.dedent('''
        def f(n: int) -> int:
            k = 0
            while k != n:
                k = k + 1
            return k
    ''')
    node = ast.parse(src).body[0]
    t = Target(Path("x.py"), "f", 1, node, Spec(), None)
    loop_line = next(x for x in ast.walk(node) if isinstance(x, ast.While)).lineno
    t.loops = {loop_line: LoopSpec(invariants=["0 <= k"])}
    cands = _invariant_candidates(t, loop_line)
    assert "k >= 0" in cands and "k <= n" in cands and "n <= k" in cands
    assert "0 <= k" not in cands  # already written
    assert not any("(" in c for c in cands)  # plain names need no parentheses


# ---------- invariant synthesis from scratch ----------

def test_invariants_synthesized_for_unannotated_loops(tmp_path):
    reports = check_source(tmp_path, '''
        def linear_search(xs: list[int], target: int) -> bool:
            """
            post: result == (target in xs)
            """
            for x in xs:
                if x == target:
                    return True
            return False

        def count_to(n: int) -> int:
            """
            pre: n >= 0
            post: result == 3 * n
            """
            c = 0
            for i in range(n):
                c += 3
            return c

        def transfer(a: int, b: int) -> int:
            """
            pre: a >= 0 and b >= 0
            post: result == a + b
            """
            x, y = a, b
            while x > 0:
                x -= 1
                y += 1
            return y
    ''')
    expect = {"linear_search": "all(not (xs[j] == target) for j in range(_index))",
              "count_to": "c == 3 * i", "transfer": "x + y == a + b"}
    for name, invariant in expect.items():
        r = reports[name]
        assert r.verdict == "PROVED" and r.method == "Z3 + invariants", (name, r.detail, r.notes)
        assert any(n.startswith("synthesized") and f"`{invariant}`" in n for n in r.notes), (name, r.notes)
    assert any("inferred the measure `x` for the loop" in n for n in reports["transfer"].notes)


def test_synthesis_never_hides_a_bug(tmp_path):
    reports = check_source(tmp_path, '''
        def running_max(xs: list[int]) -> int:
            """
            pre: len(xs) > 0
            post: result == max(xs)
            """
            best = 0
            for x in xs:
                if x > best:
                    best = x
            return best
    ''')
    r = reports["running_max"]
    assert r.verdict == "COUNTEREXAMPLE" and max(r.counterexample["xs"]) < 0


def test_written_invariants_are_not_synthesized_over(tmp_path):
    reports = check_source(tmp_path, '''
        def total(xs: list[int]) -> int:
            """
            post: result == sum(xs)
            """
            t = 0
            # invariant: t == sum(xs[:_index])
            for x in xs:
                t += x
            return t
    ''')
    assert not any("synthesized" in n for n in reports["total"].notes)
    assert reports["total"].verdict == "PROVED"


def test_synthesis_candidates():
    from verigate.engine import _synthesis_candidates
    from verigate.spec import Spec, Target
    src = textwrap.dedent('''
        def f(xs: list[int], n: int) -> int:
            t = 5
            out = []
            for x in xs:
                t += x
                out.append(x + 1)
                if x < 0:
                    return 0
            return t
    ''')
    node = ast.parse(src).body[0]
    t = Target(Path("x.py"), "f", 1, node, Spec(), None)
    line = next(x for x in ast.walk(node) if isinstance(x, ast.For)).lineno
    cands = _synthesis_candidates(t, line)
    assert "t == 5 + sum(xs[:_index])" in cands
    assert "len(out) == _index" in cands
    assert "all(out[j] == xs[j] + 1 for j in range(_index))" in cands
    assert "all(not (xs[j] < 0) for j in range(_index))" in cands


# ---------- richer synthesis templates ----------

def test_running_max_and_min_synthesized(tmp_path):
    reports = check_source(tmp_path, '''
        def running_max(xs: list[int]) -> int:
            """
            pre: len(xs) > 0
            post: result == max(xs)
            """
            best = xs[0]
            for x in xs:
                if x > best:
                    best = x
            return best

        def running_min(xs: list[int]) -> int:
            """
            pre: len(xs) > 0
            post: result == min(xs)
            """
            low = xs[0]
            for x in xs:
                if low > x:
                    low = x
            return low
    ''')
    for name, kind in (("running_max", "max"), ("running_min", "min")):
        r = reports[name]
        assert r.verdict == "PROVED", (name, r.detail, r.notes)
        assert any(f"== {kind}(xs[:_index])" in n for n in r.notes), (name, r.notes)


def test_index_and_counter_loops_synthesized(tmp_path):
    reports = check_source(tmp_path, '''
        def index_total(xs: list[int]) -> int:
            """
            post: result == sum(xs)
            """
            t = 0
            for i in range(len(xs)):
                t += xs[i]
            return t

        def while_find(xs: list[int], target: int) -> int:
            """
            post: result == -1 or (0 <= result < len(xs) and xs[result] == target)
            post: (result != -1) == (target in xs)
            """
            i = 0
            while i < len(xs):
                if xs[i] == target:
                    return i
                i += 1
            return -1
    ''')
    assert reports["index_total"].verdict == "PROVED"
    assert any("`t == sum(xs[:i])`" in n for n in reports["index_total"].notes)
    r = reports["while_find"]
    assert r.verdict == "PROVED", (r.detail, r.notes)
    assert any("inferred the measure `len(xs) - i`" in n for n in r.notes)


def test_binary_search_synthesized_from_scratch(tmp_path):
    reports = check_source(tmp_path, '''
        def binary_search(xs: list[int], target: int) -> int:
            """
            pre: all(xs[i] <= xs[j] for i in range(len(xs)) for j in range(i, len(xs)))
            post: result == -1 or (0 <= result < len(xs) and xs[result] == target)
            post: (result != -1) == (target in xs)
            """
            lo, hi = 0, len(xs) - 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if xs[mid] == target:
                    return mid
                if xs[mid] < target:
                    lo = mid + 1
                else:
                    hi = mid - 1
            return -1
    ''')
    r = reports["binary_search"]
    assert r.contract_proved and r.method == "Z3 + invariants", (r.detail, r.notes)
    synthesized = next(n for n in r.notes if n.startswith("synthesized"))
    assert "all(xs[j] != target for j in range(lo))" in synthesized
    assert "all(xs[j] != target for j in range(hi + 1, len(xs)))" in synthesized
    assert any("inferred the measure `hi - lo`" in n for n in r.notes)


def test_richer_templates_candidates():
    from verigate.engine import _synthesis_candidates
    from verigate.spec import Spec, Target
    src = textwrap.dedent('''
        def f(xs: list[int]) -> int:
            best = xs[0]
            c = 0
            for x in xs:
                if x > best:
                    best = x
                if x < 0:
                    c += 1
            return best
    ''')
    node = ast.parse(src).body[0]
    t = Target(Path("x.py"), "f", 1, node, Spec(), None)
    line = next(n for n in ast.walk(node) if isinstance(n, ast.For)).lineno
    cands = _synthesis_candidates(t, line)
    assert "_index == 0 or best == max(xs[:_index])" in cands
    assert "_index > 0 or best == xs[0]" in cands
    assert "c <= _index" in cands and "c >= 0" in cands
