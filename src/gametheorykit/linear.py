"""What a linear program can say about a game: strategies to forget, and agreements."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_array, vstack

from .game import Array, Game


@dataclass(frozen=True)
class Agreement:
    """Someone draws a profile and tells each player their part, and nobody wins by ignoring it."""

    game: Game
    chances: Array
    """Probability of each profile: ``chances[a, b, ...]``."""

    @property
    def payoffs(self) -> Array:
        """What each player gets on average."""
        return np.array([float((table * self.chances).sum()) for table in self.game.payoffs])


def undominated(game: Game) -> Game:
    """Remove the strategies that are never a good idea, until there are no more.

    A strategy goes away if another one, or a mixture, is better against everything. The
    equilibria are the same.

    Examples
    --------
    >>> from gametheorykit import classic
    >>> print(undominated(classic.prisoners_dilemma()))
             betray
    betray   1, 1
    """
    keep = [list(range(size)) for size in game.shape]
    again = True
    while again:
        again = False
        for player, mine in enumerate(keep):
            for one in list(mine):
                if len(mine) > 1 and _is_dominated(game.payoffs[player], keep, player, one):
                    mine.remove(one)
                    again = True
    return game.restrict(*keep)


def _is_dominated(table: Array, keep: list[list[int]], player: int, one: int) -> bool:
    part = np.moveaxis(table[np.ix_(*keep)], player, 0).reshape(len(keep[player]), -1)
    row = keep[player].index(one)
    gains = np.delete(part, row, axis=0) - part[row]
    if (gains.min(axis=1) > 0).any():
        return True
    if (gains.max(axis=0) <= 0).any():
        return False
    # Look for the mixture with the largest advantage in its worst case.
    rows, columns = gains.shape
    size = np.abs(gains).max()
    found = linprog(
        np.append(np.zeros(rows), -1.0),
        A_ub=np.hstack([-gains.T / size, np.ones((columns, 1))]),
        b_ub=np.zeros(columns),
        A_eq=np.append(np.ones(rows), 0.0)[None],
        b_eq=[1.0],
        bounds=[(0, None)] * rows + [(None, None)],
    )
    return bool(-found.fun > 1e-9)


def correlated(game: Game, weights: Sequence[float] | None = None) -> Agreement:
    """Return the best agreement that everyone wants to keep: a correlated equilibrium.

    Parameters
    ----------
    game
        A game with any number of players.
    weights
        How much the payoff of each player matters. Without them, all the same.

    Examples
    --------
    Two drivers go one against the other. If both go straight they crash, and the first one who
    turns loses. An agreement gives more than any equilibrium without it:

    >>> chicken = Game.symmetric([[6, 2], [7, 0]], ["turn", "straight"])
    >>> found = correlated(chicken)
    >>> print(found.chances.round(2), found.payoffs.round(2))
    [[0.5  0.25]
     [0.25 0.  ]] [5.25 5.25]
    """
    many = len(game.shape)
    scale = np.ones(many) if weights is None else np.array(weights, dtype=float)
    if scale.shape != (many,):
        raise ValueError("there has to be one weight for each player")
    cells = np.arange(game.payoffs[0].size).reshape(game.shape)
    rows = []
    for player, table in enumerate(game.payoffs):
        places = np.moveaxis(cells, player, 0).reshape(game.shape[player], -1)
        gains = np.moveaxis(table, player, 0).reshape(game.shape[player], -1)
        for told in range(len(places)):
            for other in range(len(places)):
                if other != told:
                    extra = gains[other] - gains[told]
                    at = (np.zeros(len(extra), dtype=int), places[told])
                    rows.append(csr_array((extra, at), shape=(1, cells.size)))
    limits = {"A_ub": vstack(rows), "b_ub": np.zeros(len(rows))} if rows else {}
    found = linprog(
        -np.tensordot(scale, game.payoffs, axes=1).ravel(),
        **limits,
        A_eq=np.ones((1, cells.size)),
        b_eq=[1.0],
        bounds=(0, None),
    )
    chances = np.clip(found.x, 0, None).reshape(game.shape)
    return Agreement(game, chances / chances.sum())
