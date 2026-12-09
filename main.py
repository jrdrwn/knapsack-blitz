"""0/1 Knapsack Blitz: Fastest Solver Wins.

Exact 0/1 knapsack solver, Python 3.13 stdlib only. Reads the batch of cases
from /input/<id>.in (the only file in /input) and writes one answer per case
to /output/<id>.out. Standard input is closed and standard output is not read.

Per case the solver picks the cheapest exact method the case's bounds allow:
  - all usable items fit -> their total value;
  - meet in the middle (n <= 30);
  - DP over capacities (n * W <= 2,000,000);
  - DP over values (n * total value <= 2,000,000);
  - Pareto-frontier DP as a fallback (exact, always applicable).
Deterministic: no clock, no randomness, no environment reads.
"""

import os
import sys
from bisect import bisect_right

# Below this capacity (or total value) the explicit reversed loop beats the
# list-comprehension slice update; above it the slice update wins.
_SLICE_THRESHOLD = 256


def solve_capacity(items, W):
    """Max value, DP over capacities. items: (weight, value), weight <= W."""
    dp = [0] * (W + 1)
    if W < _SLICE_THRESHOLD:
        for w, v in items:
            for c in range(W, w - 1, -1):
                nv = dp[c - w] + v
                if nv > dp[c]:
                    dp[c] = nv
    else:
        for w, v in items:
            dp[w:] = [a if a >= b + v else b + v for a, b in zip(dp[w:], dp)]
    return dp[W]


def solve_value(items, W, total_v):
    """Max value, DP over values: dp[s] = min weight achieving value s."""
    INF = 1 << 62
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    if total_v < _SLICE_THRESHOLD:
        for w, v in items:
            if v == 0:
                continue
            for s in range(total_v, v - 1, -1):
                nw = dp[s - v] + w
                if nw < dp[s]:
                    dp[s] = nw
    else:
        for w, v in items:
            if v == 0:
                continue
            dp[v:] = [a if a <= b + w else b + w for a, b in zip(dp[v:], dp)]
    for s in range(total_v, -1, -1):
        if dp[s] <= W:
            return s
    return 0


def _subsets(part, W):
    """All (weight, value) pairs of subsets of part with weight <= W,
    pruned to the Pareto frontier (sorted by weight, strictly rising value)."""
    res = [(0, 0)]
    for w, v in part:
        res += [(w0 + w, v0 + v) for (w0, v0) in res if w0 + w <= W]
    res.sort()
    pruned = []
    best = -1
    for w0, v0 in res:
        if v0 > best:
            pruned.append((w0, v0))
            best = v0
    return pruned


def solve_mitm(items, W):
    """Max value by meet in the middle (n <= 30)."""
    half = len(items) // 2
    left = _subsets(items[:half], W)
    right = _subsets(items[half:], W)
    rw = [w for w, _ in right]
    best = 0
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            tot = v + right[i][1]
            if tot > best:
                best = tot
    return best


def solve_frontier(items, W):
    """Max value by Pareto-frontier DP. Exact fallback for any case."""
    frontier = [(0, 0)]
    for w, v in items:
        new = [(w0 + w, v0 + v) for (w0, v0) in frontier if w0 + w <= W]
        merged = sorted(frontier + new)
        pruned = []
        best = -1
        for w0, v0 in merged:
            if v0 > best:
                pruned.append((w0, v0))
                best = v0
        frontier = pruned
    return frontier[-1][1]


def solve_case(items, W):
    """Max total value of a subset of items with total weight <= W."""
    usable = [(w, v) for (w, v) in items if w <= W and v > 0]
    if not usable:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    n = len(usable)
    cap_cost = n * W
    val_cost = n * total_v
    mitm_cost = (1 << (n // 2 + 1)) * 8 if n <= 30 else None
    best_cost = None
    best_method = None
    if mitm_cost is not None and (best_cost is None or mitm_cost < best_cost):
        best_cost = mitm_cost
        best_method = 0
    if cap_cost <= 2_000_000 and (best_cost is None or cap_cost < best_cost):
        best_cost = cap_cost
        best_method = 1
    if val_cost <= 2_000_000 and (best_cost is None or val_cost < best_cost):
        best_cost = val_cost
        best_method = 2
    if best_method == 0:
        return solve_mitm(usable, W)
    if best_method == 1:
        return solve_capacity(usable, W)
    if best_method == 2:
        return solve_value(usable, W, total_v)
    return solve_frontier(usable, W)


def verify():
    """Smoke test: run the solver on synthetic cases and check the gate.

    Covers the brief's examples (70; 0 and 11), the edge cases (empty, zero
    capacity, exact fit, zero values, huge weights) and a brute-force
    cross-check on small random cases. Prints VERIFY PASS or VERIFY FAIL.
    """
    checks = [
        ([(5, 10), (4, 40), (6, 30)], 10, 70),
        ([(10, 100)], 5, 0),
        ([(3, 5), (4, 6)], 7, 11),
        ([], 0, 0),
        ([], 5, 0),
        ([(1, 5), (2, 6)], 0, 0),
        ([(5, 10)], 5, 10),
        ([(6, 10)], 5, 0),
        ([(1, 0), (2, 0)], 5, 0),
        ([(3, 27), (3, 27), (3, 27), (3, 27)], 6, 54),
        ([(10**12, 10**9), (10**12 - 1, 10**9 - 1)], 10**18, 2 * 10**9 - 1),
        ([(5, 50), (3, 27), (3, 27)], 6, 54),
    ]
    ok = True
    for items, W, expected in checks:
        got = solve_case(items, W)
        if got != expected:
            print(f'verify: FAIL items={items} W={W}: got {got}, want {expected}')
            ok = False
    # Brute-force cross-check on small random cases.
    import random
    random.seed(20261209)
    for _ in range(200):
        n = random.randint(0, 14)
        W = random.randint(0, 50)
        items = [(random.randint(1, 30), random.randint(0, 50)) for _ in range(n)]
        best = 0
        for mask in range(1 << n):
            w = 0
            v = 0
            for i in range(n):
                if mask >> i & 1:
                    w += items[i][0]
                    v += items[i][1]
            if w <= W and v > best:
                best = v
        if solve_case(items, W) != best:
            print(f'verify: FAIL random items={items} W={W}')
            ok = False
            break
    print('VERIFY PASS' if ok else 'VERIFY FAIL')
    return 0 if ok else 1


def main():
    if '--verify' in sys.argv:
        sys.exit(verify())
    names = [f for f in os.listdir('/input') if f.endswith('.in')]
    name = names[0]
    in_path = '/input/' + name
    out_path = '/output/' + name[:-3] + '.out'
    with open(in_path, 'rb') as fh:
        data = fh.read().split()
    it = iter(data)
    t = int(next(it))
    out_lines = []
    for _ in range(t):
        n = int(next(it))
        W = int(next(it))
        items = []
        for _ in range(n):
            w = int(next(it))
            v = int(next(it))
            items.append((w, v))
        out_lines.append(str(solve_case(items, W)))
    os.makedirs('/output', exist_ok=True)
    with open(out_path, 'w') as fh:
        fh.write('\n'.join(out_lines) + '\n')


if __name__ == '__main__':
    main()
