"""Very large populations: what wins more than the mean grows."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import solve_ivp

from .game import Array, Game


@dataclass(frozen=True)
class RestPoint:
    """A mixture of strategies that does not change."""

    shares: Array
    """Fraction of the population with each strategy."""
    growth: float
    """How fast a small change grows, in 1/time. If it is negative, the change disappears."""

    @property
    def stable(self) -> bool:
        """If the population comes back after any small change."""
        return self.growth < 0


def replicator(game: Game | ArrayLike, start: ArrayLike, time: ArrayLike) -> Array:
    r"""Return the shares of each strategy at some times, in a very large population.

    It solves the replicator equation, :math:`\dot x_i = x_i (u_i - \bar u)`, where :math:`u_i` is
    what the strategy gets and :math:`\bar u` the mean of the population.

    Examples
    --------
    >>> from gametheorykit import classic
    >>> shares = replicator(classic.hawk_dove(value=2, cost=3), start=[0.1, 0.9], time=[0, 5, 50])
    >>> print(shares.round(3))
    [[0.1   0.9  ]
     [0.547 0.453]
     [0.667 0.333]]
    """
    table = _table(game)
    first = np.array(start, dtype=float)
    if first.shape != (len(table),) or (first < 0).any() or abs(first.sum() - 1) > 1e-6:
        raise ValueError("the start needs one share for each strategy, and they add to 1")
    times = np.atleast_1d(np.array(time, dtype=float))
    if (np.diff(times) < 0).any() or times[0] < 0:
        raise ValueError("the times have to grow from 0")

    def change(_: float, shares: Array) -> Array:
        payoffs = table @ shares
        return np.asarray(shares * (payoffs - shares @ payoffs / shares.sum()))

    found = solve_ivp(change, (0, times[-1] or 1.0), first, "DOP853", times, rtol=1e-10, atol=1e-13)
    return np.asarray(found.y.T)


def rest_points(game: Game | ArrayLike) -> list[RestPoint]:
    """Return the mixtures that do not change in a very large population, and if they are stable.

    If there are lines of them, as with two equal strategies, only their ends are found.

    Examples
    --------
    >>> from gametheorykit import classic
    >>> for one in rest_points(classic.hawk_dove(value=2, cost=3)):
    ...     print(one.shares.round(3), one.stable)
    [1. 0.] False
    [0. 1.] False
    [0.667 0.333] True
    """
    table = _table(game)
    size = len(table)
    found = []
    for count in range(1, size + 1):
        for played in combinations(range(size), count):
            # All the strategies that are played get the same, and the shares add to 1.
            matrix = np.ones((count + 1, count + 1))
            matrix[:count, :count] = table[np.ix_(played, played)] - table.mean()
            matrix[count, count] = 0
            if np.linalg.cond(matrix) > 1e12:
                continue
            part = np.linalg.solve(matrix, np.append(np.zeros(count), 1.0))[:count]
            if part.min() <= 1e-12:
                continue
            shares = np.zeros(size)
            shares[list(played)] = part
            found.append(RestPoint(shares, _growth(table, shares)))
    return found


def _growth(table: Array, shares: Array) -> float:
    """Return the largest rate of the changes that keep the sum of the shares."""
    size = len(shares)
    if size == 1:
        return -np.inf
    payoffs = table @ shares
    mean = shares @ payoffs
    slope = np.diag(payoffs - mean) + shares[:, None] * (table - payoffs - shares @ table)
    base = np.linalg.svd(np.ones((1, size)))[2][1:]
    rate = float(np.linalg.eigvals(base @ slope @ base.T).real.max())
    return 0.0 if abs(rate) < 1e-12 * max(1.0, float(np.abs(table).max())) else rate


def _table(game: Game | ArrayLike) -> Array:
    game = game if isinstance(game, Game) else Game.symmetric(game)
    if not game.is_symmetric:
        raise ValueError("a population needs a symmetric game")
    return np.asarray(game.payoffs[0])
