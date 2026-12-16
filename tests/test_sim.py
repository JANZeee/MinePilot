import unittest

import numpy as np

from minepilot.sim import LEVELS, Simulator
from minepilot.solver import solve


class SimulatorTests(unittest.TestCase):
    def test_first_zero_and_deterministic_stream(self):
        for level, (h, w, _) in LEVELS.items():
            left, right = Simulator(level, 12), Simulator(level, 12)
            for r, c in [(0, 0), (h // 2, w // 2), (h - 1, w - 1)]:
                start = left.reset()
                right.reset()
                self.assertEqual(start.shape, (h, w))
                self.assertEqual(start.dtype, np.int8)
                self.assertTrue(np.all(start == -1))
                first, _ = left.apply([("open", r, c)])
                expected, _ = right.apply([("open", r, c)])
                self.assertEqual(first[r, c], 0)
                self.assertTrue(np.all(first[max(0, r - 1) : r + 2, max(0, c - 1) : c + 2] >= 0))
                np.testing.assert_array_equal(first, expected)
                first.fill(8)
                np.testing.assert_array_equal(left.apply([])[0], expected)

    def test_flag_and_chord(self):
        game = Simulator("beginner", 0)
        grid, _ = game.apply([("open", 0, 0)])
        proof = solve(grid, 10)
        self.assertIn((0, 7), proof.bombs)
        self.assertIn((0, 8), proof.safe)
        unchanged, _ = game.apply([("chord", 1, 7), ("open", 0, 0), ("flag", 0, 0)])
        np.testing.assert_array_equal(grid, unchanged)
        flagged, _ = game.apply([("flag", 0, 7)] * 2 + [("open", 0, 7)])
        self.assertEqual(flagged[0, 7], -2)
        self.assertEqual(flagged[0, 8], -1)
        after, outcome = game.apply([("chord", 1, 7)])
        self.assertIsNone(outcome)
        self.assertGreaterEqual(after[0, 8], 0)

    def test_wrong_chord_loses_once_and_stops_batch(self):
        game = Simulator("beginner", 0)
        board, status = game.apply([("open", 0, 0), ("flag", 0, 8), ("chord", 1, 7), ("flag", 8, 8)])
        self.assertEqual(status, "loss")
        self.assertEqual(np.count_nonzero(board == -3), 1)
        self.assertEqual(board[8, 8], -1)
        next_board, status = game.apply([("open", 8, 8)])
        self.assertEqual(status, "loss")
        np.testing.assert_array_equal(board, next_board)
        self.assertTrue(np.all(game.reset() == -1))
        self.assertIsNone(game.apply([])[1])

    def test_win_using_public_cells(self):
        game = Simulator("beginner", 0)
        board, status = game.apply([("open", 0, 0)])
        for _ in range(81):
            if status:
                break
            proof = solve(board, 10)
            self.assertTrue(proof.safe)
            board, status = game.apply([("open", *cell) for cell in proof.safe])
        self.assertEqual(status, "win")
        self.assertEqual(np.count_nonzero(board == -1), 10)
        next_board, status = game.apply([("open", *p) for p in np.ndindex(board.shape)])
        np.testing.assert_array_equal(board, next_board)
        self.assertEqual(status, "win")

    def test_reject_invalid_actions(self):
        game = Simulator("beginner", 0)
        for action in [("open", -1, 0), ("open", 0, 9), ("invalid", 2, 2)]:
            with self.assertRaises(ValueError):
                game.apply([action])


if __name__ == "__main__":
    unittest.main()
