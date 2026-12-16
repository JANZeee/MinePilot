"""Independent checks of inference from synthetic public clues."""

import itertools
import random
import unittest
from unittest.mock import patch

import numpy as np

from minepilot import solver


def neighbors(point, other):
    return max(abs(a - b) for a, b in zip(point, other)) == 1


def oracle(grid, total):
    """Tiny brute-force reference, no shared constraint or counting code."""
    cells = list(np.ndindex(grid.shape))
    hidden = [p for p in cells if grid[p] == -1]
    flags = {p for p in cells if grid[p] == -2}
    equations = [({q for q in cells if neighbors(p, q)}, grid[p]) for p in cells if grid[p] >= 0]
    models = [
        set(chosen)
        for chosen in itertools.combinations(hidden, total - len(flags))
        if all(len((set(chosen) | flags) & area) == n for area, n in equations)
    ]
    return {p: sum(p in model for model in models) / len(models) for p in hidden}


class SolverTests(unittest.TestCase):
    def test_subsets_and_propagation(self):
        grid = np.array([[-1, -1, -1], [1, 2, 1]])
        result = solver.solve(grid, 2)
        self.assertEqual(result.safe, {(0, 1)})
        self.assertEqual(result.bombs, {(0, 0), (0, 2)})
        self.assertTrue(result.exact)

    def test_global_not_just_local(self):
        # Either both ends are mined, or just the middle. Far cells create
        # two layouts for the second possibility and one for the first.
        grid = np.array([[-1, 1, -1, 1, -1, -1, -1]])
        result = solver.solve(grid, 2)
        self.assertEqual(result.risk[(0, 2)], 2 / 3)
        self.assertEqual(result.risk[(0, 5)], 1 / 3)
        result = solver.solve(grid, 1)
        self.assertEqual(result.bombs, {(0, 2)})
        self.assertEqual(len(result.safe), 4)

    def test_disconnected_components_and_flags(self):
        grid = np.array([[-1, 1, -1, 1, -1, -1, -1, 1, -1, 1, -1, -2]])
        result = solver.solve(grid, 4)
        self.assertTrue(result.exact)
        self.assertEqual(result.risk, oracle(grid, 4))
        self.assertNotIn((0, 11), result.risk)
        self.assertEqual(solver.solve(np.array([[-1, 1, -2]]), 1).safe, {(0, 0)})

    def test_uniform_and_complete(self):
        result = solver.solve(np.full((16, 30), -1, dtype=np.int8), 99)
        self.assertEqual(len(result.risk), 480)
        self.assertEqual(set(result.risk.values()), {99 / 480})
        self.assertEqual(solver.solve(np.array([[1, -2]]), 1).risk, {})

    def test_contradictions(self):
        for grid, n in [
            ([[1]], 1),
            ([[0, -2]], 1),
            ([[-1]], 2),
            ([[9]], 0),
            ([[-1, 1, -1, 1, -1]], 3),
            ([[1, -1, 0, -1]], 1),
            ([[1, -1, -1], [2, -1, -1]], 2),
            ([[-1, 0, -1]], 1),
            ([[-1, 1, -1, 1, -1, -1, 1, -1, 1, -1]], 1),
        ]:
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                solver.solve(np.asarray(grid), n)

    def test_bounded_search_does_not_certify_estimates(self):
        grid = np.array([[-1, 1, -1, -1, -1, 0, -1]])
        with patch.object(solver, "_MAX_EDGES", 0):
            result = solver.solve(grid, 2)
        self.assertFalse(result.exact)
        self.assertEqual(result.safe, {(0, 4), (0, 6)})
        self.assertFalse(result.bombs)
        self.assertTrue(0 < result.risk[(0, 2)] < 1)

    def test_against_exhaustive_layouts(self):
        rng = random.Random(524)
        cells = list(np.ndindex((3, 4)))
        for _ in range(180):
            total = rng.randrange(1, 6)
            hazards = set(rng.sample(cells, total))
            grid = np.full((3, 4), -1, dtype=np.int8)
            for point in cells:
                if point in hazards:
                    if rng.random() < 0.16:
                        grid[point] = -2
                elif rng.random() < 0.42:
                    grid[point] = sum(neighbors(point, m) for m in hazards)
            expected = oracle(grid, total)
            original = grid.copy()
            result = solver.solve(grid, total)
            self.assertTrue(result.exact)
            self.assertEqual(result.risk, expected)
            self.assertEqual(result.bombs, {p for p in expected if expected[p] == 1})
            self.assertEqual(result.safe, {p for p in expected if expected[p] == 0})
            self.assertTrue(np.array_equal(original, grid))


if __name__ == "__main__":
    unittest.main()
