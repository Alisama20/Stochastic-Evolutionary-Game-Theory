"""Random walks between states, solved with positive numbers only.

The usual way solves ``(1 - steps) x = y``, and its subtractions lose the digits of the very small
probabilities. Here the states are removed one by one, only with sums, products and divisions of
positive numbers (Grassmann, Taksar and Heyman, 1985), so all the digits are good.
"""

from __future__ import annotations

import numpy as np

from .game import Array


class Walk:
    """A walk between numbered states that only jumps to the near ones.

    Parameters
    ----------
    steps
        ``steps[state, wide + jump]`` is the probability of each jump, from ``-wide`` to ``wide``.
        The jump 0 is not used.
    out
        Probability of leaving the walk from each state.
    """

    def __init__(self, steps: Array, out: Array) -> None:
        size, wide = len(steps), steps.shape[1] // 2
        jumps = np.arange(1, wide + 1)
        rows, columns = jumps[:, None], wide + jumps[:, None] - jumps
        # Some empty states at the beginning, so all the states have the same neighbours.
        steps = np.vstack([np.zeros((wide, steps.shape[1])), steps])
        out = np.append(np.zeros(wide), out)
        self.jumps = jumps
        self.lower, self.upper = np.zeros((2, size + wide, wide))
        self.total = np.ones(size + wide)
        for state in range(size + wide - 1, wide - 1, -1):
            near = state - jumps
            to = steps[state, wide - jumps]
            total = float(to.sum() + out[state])
            if state > wide or total > 0:
                self.total[state] = total
            into = steps[near, wide + jumps] / self.total[state]
            steps[state - rows, columns] += into[:, None] * to
            out[near] += into * out[state]
            self.lower[state], self.upper[state] = into, to

    def solve(self, gains: Array) -> Array:
        """Return what is won on average from each state, with a gain in each visit."""
        wide = len(self.jumps)
        found = np.append(np.zeros(wide), gains)
        for state in range(len(found) - 1, wide - 1, -1):
            found[state - self.jumps] += self.lower[state] * found[state]
        found[:wide] = 0
        for state in range(wide, len(found)):
            near = self.upper[state] @ found[state - self.jumps]
            found[state] = (found[state] + near) / self.total[state]
        return found[wide:]

    def balance(self) -> Array:
        """Return the fraction of the time in each state, for a walk that never ends."""
        wide = len(self.jumps)
        found = np.zeros(len(self.total))
        found[wide] = 1
        for state in range(wide + 1, len(found)):
            found[state] = self.lower[state] @ found[state - self.jumps]
            if found[state] > 1e200:  # it only matters how they compare
                found /= found[state]
        return np.asarray(found[wide:] / found.sum())


def balance(steps: Array) -> Array:
    """Return the fraction of the time in each state, from the rates between all of them."""
    size = len(steps)
    wide = max(1, size - 1)
    near = np.zeros((size, 2 * wide + 1))
    for one in range(size):
        near[one, wide - one : wide - one + size] = steps[one]
    return Walk(near, np.zeros(size)).balance()


def is_connected(steps: Array) -> bool:
    """If each state can go to all the others."""
    near = np.eye(len(steps)) + (steps > 0)
    return bool((np.linalg.matrix_power(np.sign(near), len(steps)) > 0).all())
