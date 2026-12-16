"""Constrained categorical actor with on-policy REINFORCE and Adam.

The model takes only a public board, visual prototypes, and derived marginals.
NumPy is faster than a Metal dispatch for this 3 x 23 parameter last layer.
"""

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .solver import solve

ROOT = Path(__file__).resolve().parents[1]
PHASES = ("开局", "安全", "推测")
ACTIONS = {"flag": "插旗", "open": "翻开", "chord": "连开"}
FEATURES = (
    "risk",
    "logrisk",
    "excess",
    "edge",
    "corner",
    "center",
    "inner",
    "hidden",
    "clues",
    "flags",
    "low",
    "nearness",
) + tuple("clip_" + str(i) for i in range(11))


@lru_cache(maxsize=6)
def layout(h, w):
    points = [divmod(i, w) for i in range(h * w)]
    near = np.full((h * w, 8), h * w, dtype=int)
    for i, (r, c) in enumerate(points):
        j = [
            a * w + b
            for a in range(max(0, r - 1), min(h, r + 2))
            for b in range(max(0, c - 1), min(w, c + 2))
            if (a, b) != (r, c)
        ]
        near[i, : len(j)] = j
    r, c = np.indices((h, w)).reshape(2, -1)
    edges = np.minimum(r, h - 1 - r), np.minimum(c, w - 1 - c)
    center = 1 - ((r / (h - 1) - 0.5) ** 2 + (c / (w - 1) - 0.5) ** 2) * 2
    geom = np.column_stack(
        [np.minimum(*edges) == 0, np.maximum(*edges) == 0, center, np.minimum(*edges) >= 1]
    )
    return points, near, geom


@dataclass
class Decision:
    actions: list
    phase: int
    focus: tuple
    risk: float
    exact: bool
    gradient: np.ndarray
    log_prob: float

    @property
    def reason(self):
        if self.phase == 0:
            return "策略选择首格"
        if self.phase == 1:
            return "数字约束证明安全 · 按策略排序"
        return ("布局计数" if self.exact else "近似概率") + " · 策略选择风险格"

    @property
    def action(self):
        return "  ".join(
            f"{v} × {n}" for k, v in ACTIONS.items() if (n := sum(a == k for a, _, _ in self.actions))
        )


class Actor:
    def __init__(self, seed=7):
        self.rng = np.random.default_rng(seed)
        self.weights = np.zeros((3, len(FEATURES)))
        self.m = np.zeros_like(self.weights)
        self.v = np.zeros_like(self.weights)
        self.baseline = np.zeros(3)
        self.counts = np.zeros(3, dtype=int)
        self.updates = self.episodes = 0
        self.semantics = np.load(ROOT / "weights/vision.npz")["semantics"]

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(
                f,
                version=1,
                features=FEATURES,
                weights=self.weights,
                m=self.m,
                v=self.v,
                counts=self.counts,
                baseline=self.baseline,
                updates=self.updates,
                episodes=self.episodes,
                rng=json.dumps(self.rng.bit_generator.state),
            )
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)

    @classmethod
    def load(cls, path):
        obj = cls()
        with np.load(path, allow_pickle=False) as ck:
            if int(ck["version"]) != 1 or tuple(ck["features"]) != FEATURES:
                raise ValueError("策略版本不兼容")
            for key in ("weights", "m", "v", "counts", "baseline"):
                setattr(obj, key, ck[key])
            obj.updates, obj.episodes = int(ck["updates"]), int(ck["episodes"])
            obj.rng.bit_generator.state = json.loads(str(ck["rng"]))
        return obj

    def decide(self, board, mines, train=False, batch=12, conservative=False):
        h, w = board.shape
        points, near, geom = layout(h, w)
        start = bool((board == -1).all())
        if start:
            phase = 0
            cells = points
            risk = np.zeros(len(cells))
            exact = True
        else:
            res = solve(board, mines)
            exact = res.exact
            phase = 1 if res.safe else 2
            cells = sorted(res.safe) if phase == 1 else [p for p in res.risk if p not in res.bombs]
            if not cells:
                raise ValueError("没有合法动作，请检查识别与胜负状态")
            risk = np.array([res.risk[cell] for cell in cells])
            if conservative and phase == 2:
                keep = risk <= risk.min() + 0.000001
                cells = [p for p, k in zip(cells, keep) if k]
                risk = risk[keep]
        ids = np.fromiter((r * w + c for r, c in cells), int)
        flat = np.append(board.ravel(), -4)
        n = flat[near[ids]]
        mask = n != -4
        # First-level visual descriptors are similarities between the observed
        # CLIP tile types and the eleven text prompts. -4 is padding.
        visual = (self.semantics[(n + 2).clip(0)] * mask[:, :, None]).sum(1) / 8
        x = np.column_stack(
            (
                risk * 3,
                np.log(0.02 + risk),
                np.minimum((risk - risk.min()) * 10, 1),
                geom[ids],
                (n == -1).sum(1) / 8,
                (n >= 0).sum(1) / 8,
                (n == -2).sum(1) / 8,
                (n == 1).sum(1) / 8,
                (n >= 0).any(1),
                visual,
            )
        )
        logits = x @ self.weights[phase]
        # Stabilize almost identical rows so greedy ties are reproducible.
        logits = np.round(logits, 10)
        prob = np.exp(logits - logits.max())
        prob /= prob.sum()
        k = (
            int(self.rng.choice(len(cells), p=prob))
            if train
            else int(self.rng.choice(np.flatnonzero(logits == logits.max())))
        )
        focus = cells[k]
        actions = [("open", *focus)]
        if phase == 1 and batch > 1:
            # Only click certified targets in a burst. Flag for efficient chords.
            remaining = set(cells) - {focus}
            flags = set()
            options = {}
            for i in np.flatnonzero(flat > 0):
                around = [points[j] for j in near[i] if flat[j] == -1]
                if len(around) < 2:
                    continue
                bombs = set(around) & res.bombs
                cleared = set(around) - bombs
                if (
                    len(cleared) >= 2
                    and cleared <= res.safe
                    and (len(bombs) + np.count_nonzero(flat[near[i]] == -2) == flat[i])
                ):
                    options[points[i]] = (cleared, bombs)
            # An opening target can also be reached with a chord.
            remaining.add(focus)
            actions = []
            while options:
                choice = max(
                    options,
                    key=lambda p: (
                        len(options[p][0] & remaining) - len(options[p][1] - flags),
                        focus in options[p][0],
                    ),
                )
                cells_open, need = options.pop(choice)
                new_flags = need - flags
                if len(cells_open & remaining) - len(new_flags) < 1 or len(cells_open & remaining) < 2:
                    continue
                if len(actions) + len(new_flags) + 1 > batch:
                    continue
                actions.extend(("flag", *p) for p in sorted(new_flags))
                flags.update(need)
                actions.append(("chord", *choice))
                remaining -= cells_open
                if len(actions) == batch:
                    break
            order = [k] + np.argsort(-logits, kind="stable").tolist()
            for i in order:
                if len(actions) >= batch:
                    break
                if cells[i] in remaining:
                    actions.append(("open", *cells[i]))
                    remaining.remove(cells[i])
            # Keep an explicit policy-selected target in the executed batch.
            if focus in remaining:
                actions = [("open", *focus)]
        return Decision(
            actions,
            phase,
            focus,
            float(risk[k]),
            exact,
            x[k] - prob @ x,
            float(np.log(max(1e-30, prob[k]))),
        )

    def update(self, trajectory, lr=0.035):
        """One on-policy episode. Discounted return baseline per decision phase."""
        self.episodes += 1
        g = 0.0
        grads = np.zeros_like(self.weights)
        losses = []
        returns = [[], [], []]
        for d, reward in reversed(trajectory):
            g = reward + 0.975 * g
            p = d.phase
            adv = np.clip(g - self.baseline[p], -3.0, 3.0)
            grads[p] += d.gradient * adv
            losses.append(-d.log_prob * adv)
            returns[p].append(g)
        changed = False
        for p, values in enumerate(returns):
            if not values:
                continue
            self.baseline[p] += 0.05 * (np.mean(values) - self.baseline[p])
            grad = grads[p] / len(values) ** 0.5
            norm = np.linalg.norm(grad)
            if norm < 1e-10:
                continue
            changed = True
            grad /= max(1.0, norm)
            self.counts[p] += 1
            t = self.counts[p]
            self.m[p] = 0.9 * self.m[p] + 0.1 * grad
            self.v[p] = 0.999 * self.v[p] + 0.001 * grad**2
            self.weights[p] += (
                lr * (self.m[p] / (1 - 0.9**t)) / (np.sqrt(self.v[p] / (1 - 0.999**t)) + 1e-6)
            )
        self.updates += int(changed)
        return float(np.mean(losses))


def reward_for(before, after, outcome, actions, mines):
    gain = int((after >= 0).sum() - (before >= 0).sum())
    progress = gain / (before.size - mines)
    return (
        progress
        - 0.008 * len(actions)
        - 0.012
        + {"win": 1.5, "loss": -1.5, None: 0.0}[outcome]
        - (0.12 if outcome is None and np.array_equal(before, after) else 0.0)
    )
