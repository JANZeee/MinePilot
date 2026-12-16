import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from minepilot.clip import model_path
from minepilot.policy import Actor, reward_for
from minepilot.sim import LEVELS, Simulator
from minepilot.solver import solve
from minepilot.vision import ROOT, Reader, ReadError, locate

FIXTURES = Path(__file__).parent / "fixtures"


def rollout(actor, seed):
    env = Simulator("beginner", seed)
    board = env.reset()
    traj = []
    for _ in range(81):
        d = actor.decide(board, 10, train=True)
        after, result = env.apply(d.actions)
        traj.append((d, reward_for(board, after, result, d.actions, 10)))
        board = after
        if result is not None:
            actor.update(traj)
            return [d.actions for d, _ in traj], result
    raise AssertionError("episode did not terminate")


class ActorTests(unittest.TestCase):
    def test_training_and_deterministic_resume(self):
        actor = Actor(120)
        for i in range(12):
            rollout(actor, i)
        self.assertGreater(np.linalg.norm(actor.weights), 0)
        self.assertEqual(actor.updates, 12)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "chk.npz"
            actor.save(f)
            restored = Actor.load(f)
        for i in range(12, 32):
            self.assertEqual(rollout(actor, i), rollout(restored, i))
        for key in ("weights", "baseline", "m", "v", "counts"):
            np.testing.assert_array_equal(getattr(actor, key), getattr(restored, key))
        self.assertEqual(actor.updates, restored.updates)

    def test_real_update_artifacts(self):
        before = Actor.load(ROOT / "weights/pretrained.npz")
        after = Actor.load(ROOT / "weights/policy.npz")
        self.assertEqual(after.updates - before.updates, 40)
        self.assertGreater(np.linalg.norm(after.weights - before.weights), 0.001)

    def test_visible_masks_and_batch_contract(self):
        actor = Actor.load(ROOT / "weights/policy.npz")
        for level in LEVELS:
            for s in range(10):
                env = Simulator(level, s)
                board = env.reset()
                for _ in range(board.size):
                    d = actor.decide(board, LEVELS[level][-1])
                    self.assertLessEqual(len(d.actions), 12)
                    self.assertEqual(len(d.actions), len(set(d.actions)))
                    if d.phase == 1:
                        res = solve(board, LEVELS[level][-1])
                        for action, r, c in d.actions:
                            if action == "open":
                                self.assertIn((r, c), res.safe)
                            if action == "flag":
                                self.assertIn((r, c), res.bombs)
                    board, status = env.apply(d.actions)
                    if d.phase == 1:
                        self.assertNotEqual(status, "loss")
                    if status:
                        break
                self.assertIsNotNone(status)

    def test_conservative(self):
        actor = Actor()
        b = np.array([[1, -1, -1], [-1, -1, -1], [-1, -1, -1]])
        result = solve(b, 2)
        d = actor.decide(b, 2, conservative=True)
        self.assertEqual(d.risk, min(result.risk.values()))


@unittest.skipUnless(model_path().is_file(), "需要本地 CLIP 权重")
class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = Reader()

    def read(self, name):
        image = np.array(Image.open(FIXTURES / (name + ".png")).convert("RGB"))
        g = locate(image)
        return g, self.reader.read(g.crop(image))

    def test_blank_hidden_border_and_digits(self):
        g, b = self.read("beginner")
        self.assertEqual(g.level, "beginner")
        self.assertEqual(b[1].tolist(), [2, 2, 2, 1, 1, 1, 3, -1, -1])
        self.assertEqual(b[8].tolist(), [-1] * 7 + [1, 0])
        self.assertEqual(b[4, 2], -1)
        self.assertEqual(b[0, 8], -1)
        encoded = self.reader.encoded
        self.read("beginner")
        self.assertEqual(self.reader.encoded, encoded)

    def test_real_win(self):
        g, b = self.read("win")
        self.assertEqual(g.level, "advanced")
        self.assertEqual((b == -2).sum(), 99)
        self.assertEqual((b >= 0).sum(), 381)
        self.assertEqual(max(b.ravel()), 5)
        solve(b, 99)

    def test_loss_and_bad_input(self):
        _, b = self.read("loss")
        self.assertIsNone(b)
        self.assertEqual(self.reader.hit, (4, 2))
        with self.assertRaises(ReadError):
            locate(np.zeros((802, 1097, 3), np.uint8))
