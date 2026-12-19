"""Functions in the style an AI coding assistant writes, each showing one thing verigate catches.

Expected verdicts:
    clamp            PROVED          correct code, strong contract
    mean_floor       COUNTEREXAMPLE  divides by zero for an input the precondition allows
    is_leap_year     COUNTEREXAMPLE  forgets the 400-year rule
    apply_discount   VACUOUS         postcondition is always true ("make the checker pass")
    max_of_three     WEAK            contract would also accept a wrong maximum
    shipping_tier    VACUOUS         preconditions contradict each other
    dedupe           TESTED          uses a set: outside the prover, checked by property testing
    running_max      COUNTEREXAMPLE  starts from 0, wrong for all-negative lists
    apply_fee        NO_SPEC         no contract to check
    last_or_default  PROVED          list code without loops: proved for lists of any length
    linear_search    PROVED          loop with no invariant written: verigate synthesizes one
    binary_search    COUNTEREXAMPLE  `lo < hi` skips the last candidate
    total_cents      PROVED          loop invariant: proved for lists of any length
    drain            PROVED          invariant + `decreases`: also proves the loop terminates
    loyalty_points   BOUNDED         the AI's invariant is off by one; the code is checked by unrolling
    sorted_pairwise  PROVED          a lemma, proved by induction on the list's length
    find_slot        PROVED          binary search, proved for any length using the lemma
    running_balance  PROVED          the lemma applied to the list the loop builds (`# using:` on the loop)
    fee_for          PROVED          a helper with a proved contract
    charge           PROVED          calls fee_for; relies on its contract instead of its body
    refund           COUNTEREXAMPLE  calls fee_for with a negative amount, breaking its precondition
    streak_points    PROVED          recursion with `decreases:`: proved by induction for every input
    first_player_turn / second_player_turn  PROVED  mutual recursion, proved jointly by induction
    retry_all        PROVED          a loop over two counters: `# decreases: left, tries` proves it ends
    has_coupon       PROVED          recursion on `codes[1:]`: the list itself is the measure
    item_count       PROVED          recursion with no measure written: verigate infers `items`
    seats_between    PROVED          no parameter shrinks; verigate infers the gap `last - first`
    items_shipped    PROVED          the AI's invariant is incomplete; verigate adds `0 <= left` and proves it
    cheapest         PROVED          a running minimum with no invariant written: verigate synthesizes it
"""


def clamp(x: int, lo: int, hi: int) -> int:
    """Limit x to the range [lo, hi].

    pre: lo <= hi
    post: lo <= result <= hi
    post: x < lo or x > hi or result == x
    post: x >= lo or result == lo
    post: x <= hi or result == hi
    """
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def mean_floor(total: int, count: int) -> int:
    """Average of `count` items that sum to `total`, rounded down.

    pre: count >= 0
    post: result * count <= total
    """
    return total // count


def is_leap_year(year: int) -> bool:
    """Gregorian leap year.

    pre: year > 0
    post: result == (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0))
    """
    return year % 4 == 0 and year % 100 != 0


def apply_discount(price: int, percent: int) -> int:
    """Price after a percentage discount, in cents.

    pre: price >= 0
    pre: 0 <= percent <= 100
    post: result >= 0 or result < 0
    """
    return price - price * percent // 100


def max_of_three(a: int, b: int, c: int) -> int:
    """Largest of three numbers.

    post: result >= a and result >= b and result >= c
    """
    if a >= b and a >= c:
        return a
    if b >= c:
        return b
    return c


def shipping_tier(weight: int) -> int:
    """Shipping tier for a parcel weight in kg.

    pre: weight > 100 and weight < 0
    post: 1 <= result <= 3
    """
    if weight < 10:
        return 1
    if weight < 50:
        return 2
    return 3


def dedupe(items: list[int]) -> list[int]:
    """Remove duplicates, keeping the first occurrence of each value.

    post: len(result) == len(set(result))
    post: set(result) == set(items)
    post: result == sorted(set(items), key=items.index)
    """
    seen = set()
    out = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def running_max(xs: list[int]) -> int:
    """Largest value in a non-empty list.

    pre: len(xs) > 0
    post: result == max(xs)
    """
    best = 0
    for x in xs:
        if x > best:
            best = x
    return best


def apply_fee(amount: int) -> int:
    """Add a 2% platform fee."""
    return amount + amount // 50


def last_or_default(xs: list[int], default: int) -> int:
    """Last item of the list, or `default` when it is empty.

    post: len(xs) > 0 or result == default
    post: len(xs) == 0 or result == xs[len(xs) - 1]
    """
    return xs[-1] if xs else default


def linear_search(xs: list[int], target: int) -> bool:
    """Whether target occurs in xs.

    post: result == (target in xs)
    """
    for x in xs:
        if x == target:
            return True
    return False


def binary_search(xs: list[int], target: int) -> int:
    """Index of target in a sorted list, or -1 if absent.

    pre: all(xs[i] <= xs[i + 1] for i in range(len(xs) - 1))
    post: result == -1 or (0 <= result < len(xs) and xs[result] == target)
    post: (result != -1) == (target in xs)
    """
    lo, hi = 0, len(xs) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if xs[mid] == target:
            return mid
        if xs[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


def total_cents(prices: list[int]) -> int:
    """Sum of all prices.

    post: result == sum(prices)
    """
    total = 0
    # invariant: total == sum(prices[:_index])
    for p in prices:
        total += p
    return total


def drain(level: int, rate: int) -> int:
    """Lower a tank level by `rate` per step until it is empty; return the final level.

    pre: level >= 0
    pre: rate > 0
    post: result == 0
    """
    # invariant: level >= 0
    # decreases: level
    while level > 0:
        level = max(level - rate, 0)
    return level


def loyalty_points(visits: int) -> int:
    """Three points per visit.

    pre: visits >= 0
    post: result == 3 * visits
    """
    points = 0
    # invariant: points == 3 * (i + 1)
    for i in range(visits):
        points += 3
    return points


def sorted_pairwise(xs: list[int]) -> bool:
    """Adjacent order implies order between any two positions.

    lemma
    pre: all(xs[i] <= xs[i + 1] for i in range(len(xs) - 1))
    post: all(xs[i] <= xs[j] for i in range(len(xs)) for j in range(i, len(xs)))
    """
    return True


def find_slot(slots: list[int], wanted: int) -> int:
    """Position of `wanted` in sorted booking slots, or -1.

    pre: all(slots[i] <= slots[i + 1] for i in range(len(slots) - 1))
    using: sorted_pairwise(slots)
    post: result == -1 or (0 <= result < len(slots) and slots[result] == wanted)
    post: (result != -1) == (wanted in slots)
    """
    lo, hi = 0, len(slots) - 1
    # invariant: 0 <= lo and hi < len(slots) and lo <= hi + 1
    # invariant: all(slots[j] != wanted for j in range(lo))
    # invariant: all(slots[j] != wanted for j in range(hi + 1, len(slots)))
    # decreases: hi - lo + 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if slots[mid] == wanted:
            return mid
        if slots[mid] < wanted:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


def running_balance(deposits: list[int]) -> list[int]:
    """Account balance after each deposit.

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
    # using: sorted_pairwise(balances)
    for d in deposits:
        balance += d
        balances.append(balance)
    return balances


def fee_for(amount: int) -> int:
    """Card fee in cents: 2%, at least 1 cent on any positive amount.

    pre: amount >= 0
    post: 0 <= result <= amount
    post: amount == 0 or result >= 1
    """
    if amount == 0:
        return 0
    return max(1, amount // 50)


def charge(amount: int) -> int:
    """Amount charged, card fee included.

    pre: amount >= 0
    post: amount <= result <= 2 * amount
    post: amount == 0 or result > amount
    """
    return amount + fee_for(amount)


def refund(amount: int) -> int:
    """Refund minus the fee.

    pre: amount >= 0
    post: result <= amount
    """
    return amount - fee_for(-amount)


def streak_points(days: int) -> int:
    """Streak bonus: 1 point on day 1, 2 on day 2, ... (recursive).

    pre: days >= 0
    decreases: days
    post: result == days * (days + 1) // 2
    """
    if days == 0:
        return 0
    return days + streak_points(days - 1)


def first_player_turn(move: int) -> bool:
    """Whether move number `move` (0-based) belongs to the first player; players alternate.

    pre: move >= 0
    decreases: move
    post: result == (move % 2 == 0)
    """
    if move == 0:
        return True
    return second_player_turn(move - 1)


def second_player_turn(move: int) -> bool:
    """Whether move number `move` belongs to the second player.

    pre: move >= 0
    decreases: move
    post: result == (move % 2 == 1)
    """
    if move == 0:
        return False
    return first_player_turn(move - 1)


def retry_all(jobs: int, attempts: int) -> int:
    """Work through `jobs`, retrying each up to `attempts` times; returns the jobs left (none).

    pre: jobs >= 0 and attempts >= 0
    post: result == 0
    """
    left, tries = jobs, attempts
    # invariant: left >= 0 and 0 <= tries <= attempts
    # decreases: left, tries
    while left > 0:
        if tries > 0:
            tries -= 1
        else:
            left -= 1
            tries = attempts
    return left


def has_coupon(codes: list[int], code: int) -> bool:
    """Whether `code` is among the customer's coupon codes (recursive on the rest of the list).

    decreases: codes
    post: result == (code in codes)
    """
    if len(codes) == 0:
        return False
    if codes[0] == code:
        return True
    return has_coupon(codes[1:], code)


def item_count(items: list[int]) -> int:
    """Number of items in the cart (recursive; no `decreases:` written, so verigate infers it).

    post: result == len(items)
    """
    if len(items) == 0:
        return 0
    return 1 + item_count(items[1:])


def seats_between(first: int, last: int) -> int:
    """Number of seats from `first` to `last` inclusive (recursive; verigate infers `last - first`).

    post: result == max(0, last - first + 1)
    """
    if first > last:
        return 0
    return 1 + seats_between(first + 1, last)


def items_shipped(order_size: int) -> int:
    """Ship an order one item at a time; returns how many were shipped.

    pre: order_size >= 0
    post: result == order_size
    """
    shipped = 0
    left = order_size
    # invariant: shipped + left == order_size
    # decreases: left
    while left > 0:
        shipped += 1
        left -= 1
    return shipped


def cheapest(prices: list[int]) -> int:
    """Lowest price in a non-empty list (no invariant written; verigate synthesizes one).

    pre: len(prices) > 0
    post: result == min(prices)
    """
    low = prices[0]
    for p in prices:
        if p < low:
            low = p
    return low
