"""Constraint inference from a *visible* Minesweeper grid.

All counts use Python integers, even for a large unobserved interior. Only
integer equalities can certify a move. Approximate marginals never do so.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import comb
from operator import index

import numpy as np

Cell = tuple[int, int]
# Deterministic work limit per observation (edges in the assignment DAG).
_MAX_EDGES = 16_000


@dataclass
class Result:
    safe: set[Cell]
    bombs: set[Cell]
    risk: dict[Cell, float]
    exact: bool


@lru_cache(maxsize=12)
def _layout(h, w):
    coordinates = tuple(divmod(i, w) for i in range(h * w))
    near = tuple(
        tuple(
            rr * w + cc
            for rr in range(max(0, r - 1), min(h, r + 2))
            for cc in range(max(0, c - 1), min(w, c + 2))
            if (rr, cc) != (r, c)
        )
        for r, c in coordinates
    )
    return coordinates, near


def _simplify(unknown, remaining, rows):
    """Propagate forced cells and replace B with B-A for any clue A ⊂ B."""
    safe, bombs = set(), set()
    while True:
        n = len(unknown)
        if not 0 <= remaining <= n:
            raise ValueError("Impossible remaining mine count")
        zeros = unknown.copy() if remaining == 0 else set()
        ones = unknown.copy() if remaining == n else set()
        reduced, by_cell = {}, defaultdict(list)
        for cells, needed in sorted(rows, key=lambda item: len(item[0])):
            # Every subtraction removes at least one cell. Smaller equations
            # stay in the system, so the transformation preserves all models.
            while cells:
                if cells in reduced:
                    if reduced[cells] != needed:
                        raise ValueError("Clues disagree on identical neighbors")
                    break
                if not (0 <= needed <= len(cells) and 0 <= remaining - needed <= n - len(cells)):
                    raise ValueError("Impossible clue or flag count")
                if needed == 0:
                    zeros.update(cells)
                    break
                if needed == len(cells):
                    ones.update(cells)
                    break
                smaller = next((sub for x in cells for sub in by_cell[x] if sub < cells), None)
                if smaller is None:
                    reduced[cells] = needed
                    for x in cells:
                        by_cell[x].append(cells)
                    break
                cells = cells - smaller
                needed -= reduced[smaller]
            else:
                if needed:
                    raise ValueError("Unsatisfied clue with no hidden neighbors")
        if zeros & ones:
            raise ValueError("A cell was inferred both safe and mined")
        if not zeros and not ones:
            return unknown, remaining, reduced, safe, bombs
        safe.update(zeros)
        bombs.update(ones)
        unknown = unknown - zeros - ones
        remaining -= len(ones)
        rows = [(cells & unknown, k - len(cells & ones)) for cells, k in reduced.items()]


def _components(equations):
    """Visit connected clue components, finishing short open equations first.

    Cells seeing exactly the same clues are exchangeable. For each such
    group of n cells we will choose k mines in C(n,k) different ways.
    """
    touch = defaultdict(list)
    for i, cells in enumerate(equations):
        for cell in cells:
            touch[cell].append(i)
    groups = defaultdict(list)
    for cell, clues in touch.items():
        groups[tuple(clues)].append(cell)
    incident = [set() for _ in equations]
    for group in groups:
        for i in group:
            incident[i].add(group)
    unseen = set(range(len(equations)))
    while unseen:
        order, opened = [], set()
        while opened or not order:
            i = min(opened or unseen, key=lambda j: (len(incident[j]), j))
            for ids in sorted(incident[i], key=lambda g: (len(g), g)):
                order.append((ids, groups[ids]))
                for j in ids:
                    incident[j].remove(ids)
                    if incident[j]:
                        opened.add(j)
                    else:
                        opened.discard(j)
                        unseen.discard(j)
        yield order


class _Limit(Exception):
    pass


def _count(order, need, space, remaining, budget):
    """Sparse forward DP. State is (outstanding clue counts, mines used).

    Each clue has at most eight neighbors, so four bits per clue suffice.
    Clamping k to every incident clue's interval prevents nibble underflow.
    The reverse pass can then reuse these edges to get every marginal.
    """
    ids_used = {i for ids, _ in order for i in ids}
    start = sum(need[i] << (4 * i) for i in ids_used)
    ways = {(start, 0): 1}
    layers = []
    for ids, cells in order:
        size = len(cells)
        for i in ids:
            space[i] -= size
        limits = [(4 * i, space[i]) for i in ids]
        mask = sum(1 << shift for shift, _ in limits)
        factors = [comb(size, k) for k in range(size + 1)]
        after, edges = defaultdict(int), []
        for src, count in ways.items():
            packed, used = src
            lo, hi = 0, min(size, remaining - used)
            for shift, capacity in limits:
                value = (packed >> shift) & 15
                lo = max(lo, value - capacity)
                hi = min(hi, value)
            for k in range(lo, hi + 1):
                dst = (packed - k * mask, used + k)
                after[dst] += count * factors[k]
                edges.append((src, dst, k, factors[k], count))
                budget -= 1
                if budget < 0:
                    raise _Limit
        if not after:
            raise ValueError("No solution for connected clues")
        layers.append((cells, edges))
        ways = after
    return {used: v for (_, used), v in ways.items()}, layers, budget


def _convolve(a, b, limit):
    result = defaultdict(int)
    for i, x in a.items():
        for j, y in b.items():
            if i + j <= limit:
                result[i + j] += x * y
    return result


def _choose(n, k):
    return comb(n, k) if 0 <= k <= n else 0


def _marginals(unknown, remaining, equations):
    """Combine disconnected components and the interior under one mine total."""
    need = list(equations.values())
    space = list(map(len, equations))
    free = unknown.difference(*equations)
    budget = _MAX_EDGES
    components, prefixes = [], [{0: 1}]
    for order in _components(equations):
        counts, layers, budget = _count(order, need, space, remaining, budget)
        components.append((counts, layers))
        prefixes.append(_convolve(prefixes[-1], counts, remaining))
    total = sum(ways * _choose(len(free), remaining - used) for used, ways in prefixes[-1].items())
    if not total:
        raise ValueError("Clues and total number of mines are inconsistent")
    hits = {}
    if free:
        per_cell = sum(
            ways * _choose(len(free) - 1, remaining - used - 1) for used, ways in prefixes[-1].items()
        )
        hits.update(dict.fromkeys(free, per_cell))

    suffix = {0: 1}
    for j in reversed(range(len(components))):
        counts, layers = components[j]
        others = _convolve(prefixes[j], suffix, remaining)
        suffix = _convolve(counts, suffix, remaining)
        # For each possible component total, count compatible assignments
        # elsewhere on the board. Backpropagate these counts over the DAG.
        outside = {
            (0, k): sum(w * _choose(len(free), remaining - k - t) for t, w in others.items())
            for k in counts
        }
        for cells, edges in reversed(layers):
            previous = defaultdict(int)
            mined = 0
            for src, dst, k, factor, prefix in edges:
                weight = factor * outside.get(dst, 0)
                previous[src] += weight
                mined += k * prefix * weight
            hits.update(dict.fromkeys(cells, mined // len(cells)))
            outside = previous
    return hits, total


def _estimate(unknown, remaining, equations):
    """Bounded fallback. Relax local averages and the total for six sweeps."""
    risk = dict.fromkeys(unknown, remaining / len(unknown))
    rows = [*equations.items(), (unknown, remaining)]
    for _ in range(6):
        for cells, need in rows:
            delta = (need - sum(map(risk.__getitem__, cells))) / len(cells)
            for i in cells:
                risk[i] = max(0.001, min(0.999, risk[i] + delta))
    return risk


def solve(board: np.ndarray, mines: int) -> Result:
    """Read -1 hidden, -2 confirmed flag and 0..8 open cells.

    Pass the *initial* mine total, including flags. Probabilities use a uniform
    prior over layouts consistent with public clues. On an excessive search
    frontier, exact=False denotes estimates for uncertified cells only.
    """
    board = np.asarray(board)
    if board.ndim != 2 or not board.size or board.dtype.kind not in "iu":
        raise ValueError("Expected a nonempty integer grid")
    try:
        mines = index(mines)
    except TypeError as exc:
        raise ValueError("Mine count must be an integer") from exc
    coords, near = _layout(*board.shape)
    grid = board.ravel().tolist()
    hidden, rows = set(), []
    for i, value in enumerate(grid):
        if value == -1:
            hidden.add(i)
        elif value == -2:
            mines -= 1
        elif 0 <= value <= 8:
            cells = frozenset(x for x in near[i] if grid[x] == -1)
            need = value - sum(grid[x] == -2 for x in near[i])
            if cells or need:
                rows.append((cells, need))
        else:
            raise ValueError(f"Unknown visible cell value {value}")
    unknown, left, equations, safe, bombs = _simplify(hidden, mines, rows)
    try:
        hits, total = _marginals(unknown, left, equations)
        safe.update(i for i, count in hits.items() if count == 0)
        bombs.update(i for i, count in hits.items() if count == total)
        risk = {i: count / total for i, count in hits.items()}
        exact = True
    except _Limit:
        risk = _estimate(unknown, left, equations)
        exact = False
    risk.update(dict.fromkeys(safe, 0.0))
    risk.update(dict.fromkeys(bombs, 1.0))
    return Result(
        {coords[i] for i in safe},
        {coords[i] for i in bombs},
        {coords[i]: risk[i] for i in sorted(hidden)},
        exact,
    )
