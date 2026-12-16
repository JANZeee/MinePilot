"""Numerical RL rollouts, independent of the desktop application and renderer.

The actor receives detached visible arrays. This module has no desktop,
screenshot, model or solver dependencies. The first open has a zero clue.
"""

from functools import lru_cache
from operator import index
from random import Random

import numpy as np

# Repeated here to keep training workers independent of the vision stack.
LEVELS = {"beginner": (9, 9, 10), "intermediate": (16, 16, 40), "advanced": (16, 30, 99)}
HIDDEN, FLAG, HIT = -1, -2, -3


@lru_cache(maxsize=3)
def _neighbors(h, w):
    return tuple(
        tuple(
            a * w + b
            for a in range(max(0, r - 1), min(h, r + 2))
            for b in range(max(0, c - 1), min(w, c + 2))
            if (a, b) != (r, c)
        )
        for r in range(h)
        for c in range(w)
    )


class Simulator:
    """Each seed defines a reproducible stream of episodes.

    reset() advances to a new game. The first valid open samples mine indices
    uniformly without replacement outside its clipped 3×3 neighborhood.
    """

    def __init__(self, level: str, seed: int):
        if level not in LEVELS:
            raise ValueError(f"Unknown level {level!r}")
        self._h, self._w, self._mines = LEVELS[level]
        self._near = _neighbors(self._h, self._w)
        self._rng = Random(index(seed))
        self.reset()

    def _observation(self):
        return np.array(self._visible, dtype=np.int8).reshape(self._h, self._w)

    def reset(self) -> np.ndarray:
        self._visible = [HIDDEN] * (self._h * self._w)
        self._left = len(self._visible) - self._mines
        self._outcome = None
        self.__values = None
        return self._observation()

    def __sample(self, first):
        protected = {first, *self._near[first]}
        choices = [i for i in range(len(self._visible)) if i not in protected]
        selected = self._rng.sample(choices, self._mines)
        values = [0] * len(self._visible)
        for mine in selected:
            for neighbor in self._near[mine]:
                values[neighbor] += 1
        for mine in selected:
            values[mine] = HIT
        return values

    def _open(self, cell):
        visible = self._visible
        if visible[cell] != HIDDEN:
            return
        if self.__values is None:
            self.__values = self.__sample(cell)
        stack = [cell]
        while stack:
            i = stack.pop()
            if visible[i] != HIDDEN:
                continue
            value = self.__values[i]
            visible[i] = value
            if value == HIT:
                self._outcome = "loss"
                return
            self._left -= 1
            if not self._left:
                self._outcome = "win"
                return
            if value == 0:
                stack.extend(self._near[i])

    def apply(self, actions: list[tuple[str, int, int]]) -> tuple[np.ndarray, str | None]:
        """Execute a batch in order. A terminal transition truncates the batch."""
        for kind, r, c in actions:
            if self._outcome is not None:
                break
            r, c = index(r), index(c)
            if not (0 <= r < self._h and 0 <= c < self._w):
                raise ValueError(f"Cell out of range: {(r, c)}")
            i = r * self._w + c
            if kind == "open":
                self._open(i)
            elif kind == "flag":
                if self._visible[i] == HIDDEN:
                    self._visible[i] = FLAG
            elif kind == "chord":
                clue = self._visible[i]
                near = self._near[i]
                if clue > 0 and sum(self._visible[j] == FLAG for j in near) == clue:
                    for j in near:
                        self._open(j)
                        if self._outcome is not None:
                            break
            else:
                raise ValueError(f"Unknown action {kind!r}")
        return self._observation(), self._outcome
