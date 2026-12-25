"""From the growth of mixed populations to the game that they play."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import theilslopes

from .game import Array, Game


@dataclass(frozen=True)
class Measured:
    """A game that comes from an experiment, with its errors."""

    game: Game
    errors: Array
    """Standard error of each number of ``game.payoffs[0]``."""
    covariances: Array
    """Covariance of the numbers of each row."""

    def draws(self, many: int = 10_000, seed: int = 0) -> Array:
        """Return many games that are compatible with the experiment, one after another."""
        random = np.random.default_rng(seed)
        rows = [
            random.multivariate_normal(row, one, many, method="eigh")
            for row, one in zip(self.game.payoffs[0], self.covariances, strict=True)
        ]
        return np.stack(rows, axis=1)

    def invades(self, many: int = 10_000, seed: int = 0) -> Array:
        """Return how sure it is that a rare strategy grows more than a common one.

        ``invades()[a, b]`` is the probability that a few individuals with the strategy ``a`` grow
        faster than a population where almost all have ``b``.
        """
        games = self.draws(many, seed)
        common = np.diagonal(games, axis1=1, axis2=2)[:, None, :]
        found: Array = (games > common).mean(axis=0)
        np.fill_diagonal(found, 0.5)
        return found

    def outcomes(self, many: int = 10_000, seed: int = 0) -> dict[str, float]:
        """Return the probability of each end, for two strategies."""
        if self.game.shape != (2, 2):
            raise ValueError("this is only for two strategies, see invades")
        games = self.draws(many, seed)
        first = games[:, 0, 1] > games[:, 1, 1]
        second = games[:, 1, 0] > games[:, 0, 0]
        one, other = self.game.strategies[0]
        return {
            f"{one} wins": float((first & ~second).mean()),
            f"{other} wins": float((second & ~first).mean()),
            "they live together": float((first & second).mean()),
            "the most common one wins": float((~first & ~second).mean()),
        }

    def __str__(self) -> str:
        names = self.game.strategies[0]
        each = zip(self.game.payoffs[0], self.errors, strict=True)
        rows = [["", *names]]
        rows += [
            [name, *(f"{x:.3g} +- {e:.2g}" for x, e in zip(*one, strict=True))]
            for name, one in zip(names, each, strict=True)
        ]
        wide = [max(map(len, column)) for column in zip(*rows, strict=True)]
        lines = ("   ".join(f"{c:<{w}}" for c, w in zip(row, wide, strict=True)) for row in rows)
        return "\n".join(line.rstrip() for line in lines)


def measure(
    shares: ArrayLike, growth: ArrayLike, strategies: Sequence[str] | None = None
) -> Measured:
    r"""Find the game that a mixed population plays, from how fast each part grows.

    Mix the strategies in different proportions, for example two kinds of cells, and measure how
    fast each one grows. With :math:`w_a = \sum_b A_{ab} x_b` the numbers :math:`A_{ab}` are the
    game. Unlike other games, nobody has to say what the payoffs are.

    Parameters
    ----------
    shares
        ``shares[k, b]`` is the share of the strategy ``b`` in the mixture ``k``, at the beginning.
    growth
        ``growth[k, a]`` is how fast the strategy ``a`` grows there, or ``nan`` if it is not
        there: see `growth_rate`.
    strategies
        The names of the strategies.

    Examples
    --------
    >>> shares = [[1, 0], [0.7, 0.3], [0.5, 0.5], [0.2, 0.8], [0, 1]]
    >>> growth = [[1.0, np.nan], [1.6, 1.32], [2.02, 1.18], [2.6, 1.13], [np.nan, 1.0]]
    >>> print(measure(shares, growth, ["fast", "slow"]))
           fast            slow
    fast   1 +- 0.0096     3.01 +- 0.027
    slow   1.43 +- 0.071   1.01 +- 0.037
    """
    mixed, rates = np.array(shares, dtype=float), np.array(growth, dtype=float)
    if mixed.ndim != 2 or mixed.shape != rates.shape:
        raise ValueError("shares and growth need one row for each mixture, and the same columns")
    if (mixed < 0).any() or (np.abs(mixed.sum(axis=1) - 1) > 1e-6).any():
        raise ValueError("the shares have to be positive and add to 1")
    many = mixed.shape[1]
    table, covariances = np.zeros((many, many)), np.zeros((many, many, many))
    for row in range(many):
        there = np.isfinite(rates[:, row])
        x, y = mixed[there], rates[there, row]
        if len(y) <= many or np.linalg.matrix_rank(x, tol=1e-6) < many:
            raise ValueError("there are not enough different mixtures to find the game")
        inverse = np.linalg.inv(x.T @ x)
        table[row] = inverse @ x.T @ y
        # Some mixtures are worse measured than others, so the errors come from the distances.
        weight = np.einsum("ki,ij,kj->k", x, inverse, x)
        left = (y - x @ table[row]) / np.maximum(1 - weight, 1e-9)
        covariances[row] = inverse @ (x.T * left**2) @ x @ inverse
    errors = np.sqrt(np.diagonal(covariances, axis1=1, axis2=2))
    return Measured(Game.symmetric(table, strategies), errors, covariances)


def growth_rate(time: ArrayLike, sizes: ArrayLike) -> Array:
    """Return how fast some populations grow, in 1/(units of the time).

    It is the median of the slopes between all the pairs of points, of the logarithm of the size,
    so some wrong points do not change it.

    Parameters
    ----------
    time
        When each measurement was done.
    sizes
        ``sizes[t, ...]``: one population for each column. If it is not positive it does not count.

    Examples
    --------
    >>> growth_rate([0, 1, 2, 3], [[10, 50], [20, 55], [40, 62], [80, 68]]).round(3)
    array([0.693, 0.104])
    """
    when, many = np.array(time, dtype=float), np.array(sizes, dtype=float)
    if when.ndim != 1 or len(many) != len(when):
        raise ValueError("there has to be one row of sizes for each time")
    flat = many.reshape(len(when), -1)
    found = np.full(flat.shape[1], np.nan)
    for k, one in enumerate(flat.T):
        there = one > 0
        if there.sum() > 2:
            found[k] = theilslopes(np.log(one[there]), when[there])[0]
    return found.reshape(many.shape[1:])
