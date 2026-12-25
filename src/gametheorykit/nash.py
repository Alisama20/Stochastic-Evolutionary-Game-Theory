"""Equilibria: profiles where nobody wins by changing alone."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import combinations
from math import comb
from typing import Any, overload

import numpy as np
from scipy.optimize import linprog

from .game import Array, Game, Profile
from .tree import Plan, Tree, backward, safest

LARGEST = 3_000_000  # corners to look at


def pure_equilibria(game: Game) -> list[Profile]:
    r"""Return the equilibria where every player always does the same.

    Examples
    --------
    >>> from gametheorykit import classic
    >>> for one in pure_equilibria(classic.stag_hunt()):
    ...     print(one, end="\n\n")
    player 1: stag 1 (gets 4)
    player 2: stag 1 (gets 4)
    <BLANKLINE>
    player 1: hare 1 (gets 3)
    player 2: hare 1 (gets 3)
    <BLANKLINE>
    """
    best = [
        table >= table.max(axis=player, keepdims=True) - 1e-12 * _size(table)
        for player, table in enumerate(game.payoffs)
    ]
    return [Profile(game, game.mixed(*map(int, one))) for one in np.argwhere(np.all(best, axis=0))]


def equilibria(game: Game) -> list[Profile]:
    """Return all the equilibria of a game of two players, pure and mixed.

    Some games have an infinite number of them. They are lines or faces, and this function gives
    their corners.

    It looks at all the corners, so it is for games of up to 12 strategies for each player.
    `equilibrium` finds one in much larger games, and in games of more players.

    Examples
    --------
    >>> from gametheorykit import classic
    >>> for one in equilibria(classic.hawk_dove(value=2, cost=3)):
    ...     print(one[0].round(3), one[1].round(3), one.payoffs.round(3))
    [1. 0.] [0. 1.] [2. 0.]
    [0. 1.] [1. 0.] [0. 2.]
    [0.667 0.333] [0.667 0.333] [0.333 0.333]
    """
    if len(game.shape) != 2:
        raise ValueError("this is for two players: use pure_equilibria or equilibrium")
    if comb(sum(game.shape), game.shape[0]) > LARGEST:
        raise ValueError("the game is too large to find all its equilibria: use equilibrium")
    first, second = (1 + _scaled(table) for table in game.payoffs)
    # Two corners are an equilibrium if each strategy is not played, or is a best answer.
    ones, slack_ones = _corners(second.T)
    others, slack_others = _corners(first)
    idle = np.hstack([ones > 0, slack_ones > 0])
    lazy = np.hstack([slack_others > 0, others > 0])
    found = [
        Profile(game, (ones[a] / ones[a].sum(), others[b] / others[b].sum()))
        for a, b in np.argwhere(idle.astype(np.float32) @ lazy.T.astype(np.float32) == 0)
    ]
    return sorted(found, key=_order)


def _order(profile: Profile) -> tuple[list[int], list[float]]:
    """Put the pure equilibria first, and the first strategies before the others."""
    played = [int(np.count_nonzero(one)) for one in profile.strategies]
    return played, (-np.concatenate(profile.strategies).round(9)).tolist()


@overload
def equilibrium(game: Game) -> Profile: ...
@overload
def equilibrium(game: Tree) -> Plan: ...
def equilibrium(game: Game | Tree) -> Profile | Plan:
    """Return one equilibrium of any game.

    With two players it uses the method of Lemke and Howson, or a linear program if one wins what
    the other loses. With more players it follows people that make fewer and fewer mistakes, until
    they make none: see `quantal_response`.

    In a game in turns nobody believes an empty threat. If the players see everything it goes from
    the end to the beginning, and if not it follows the mistakes. For two players where one wins
    what the other loses it is a linear program, also for a game with thousands of turns.

    Examples
    --------
    >>> from gametheorykit import classic
    >>> print(equilibrium(classic.rock_paper_scissors()))
    player 1: rock 0.3333, paper 0.3333, scissors 0.3333 (gets 0)
    player 2: rock 0.3333, paper 0.3333, scissors 0.3333 (gets 0)
    """
    from .quantal import without_mistakes, without_threats

    if isinstance(game, Tree):
        if game.sees_all:
            return backward(game)
        if len(game.players) == 2 and np.ptp(game.payoffs.sum(axis=1)) <= 1e-12 * _size(
            game.payoffs
        ):
            return safest(game)
        return without_threats(game)
    if len(game.shape) != 2:
        return without_mistakes(game)
    if np.ptp(game.payoffs.sum(axis=0)) <= 1e-12 * _size(game.payoffs):
        first = _safest(game.payoffs[0])
        return Profile(game, (first, _safest(game.payoffs[1].T)))
    limit = 1e-9 * _size(game.payoffs)
    for found in _lemke_howson(game):
        if found.regret < limit:
            return found
    return without_mistakes(game)


def _size(table: Array) -> float:
    return float(np.abs(table).max()) or 1.0


def _scaled(table: Array) -> Array:
    """Return the payoffs between 0 and 1. The equilibria are the same."""
    return np.asarray((table - table.min()) / (float(np.ptp(table)) or 1.0))


def _corners(table: Array) -> tuple[Array, Array]:
    """Return the corners of ``table @ z <= 1, z >= 0``, and what is left in each inequality."""
    many, size = table.shape
    points = []
    for count in range(1, min(many, size) + 1):
        for rows, columns in _batches(many, size, count):
            square = table[rows[:, :, None], columns[:, None, :]]
            good = np.abs(np.linalg.det(square)) > 1e-12
            if not good.any():
                continue
            part = np.linalg.solve(square[good], np.ones((good.sum(), count, 1)))[..., 0]
            point = np.zeros((len(part), size))
            np.put_along_axis(point, columns[good], part, axis=1)
            inside = (part > -1e-11).all(axis=1) & (point @ table.T < 1 + 1e-9).all(axis=1)
            points.append(point[inside])
    found = np.concatenate(points)
    found[found < 1e-11] = 0
    found = found[np.unique(found.round(9), axis=0, return_index=True)[1]]
    slack = 1 - found @ table.T
    slack[slack < 1e-9] = 0
    return found, slack


def _batches(many: int, size: int, count: int) -> Iterator[tuple[Any, Any]]:
    """Give all the pairs of ``count`` rows and columns, some thousands at a time."""
    columns = np.array(list(combinations(range(size), count)))
    step = max(1, 20_000 // len(columns))
    every = list(combinations(range(many), count))
    for start in range(0, len(every), step):
        rows = np.array(every[start : start + step])
        yield np.repeat(rows, len(columns), axis=0), np.tile(columns, (len(rows), 1))


def _safest(table: Array) -> Array:
    """Return the strategy whose worst result is the best one."""
    rows, columns = table.shape
    scaled = _scaled(table)
    found = linprog(
        np.append(np.zeros(rows), -1.0),
        A_ub=np.hstack([-scaled.T, np.ones((columns, 1))]),
        b_ub=np.zeros(columns),
        A_eq=np.append(np.ones(rows), 0.0)[None],
        b_eq=[1.0],
        bounds=[(0, None)] * rows + [(None, None)],
        method="highs-ds",
    )
    chances = np.clip(found.x[:-1], 0, None)
    return np.asarray(chances / chances.sum())


def _lemke_howson(game: Game) -> Iterator[Profile]:
    """Give the equilibrium that is reached from each strategy."""
    rows, columns = game.shape
    first, second = (1 + _scaled(table) for table in game.payoffs)
    # A few of the paths are very long, so the short ones go first.
    turns = [50 * 10**k for k in range(6)]
    for longest, start in ((a, b) for a in turns for b in range(rows + columns)):
        # One table for each player, with a column for each strategy of both and the right side.
        tables = [
            np.hstack([second.T, np.eye(columns), np.ones((columns, 1))]),
            np.hstack([np.eye(rows), first, np.ones((rows, 1))]),
        ]
        base = [np.arange(rows, rows + columns), np.arange(rows)]
        slack = [slice(rows, rows + columns), slice(0, rows)]
        enter, side = start, int(start >= rows)
        for _ in range(longest):
            table = tables[side]
            row = _leaves(table, enter, slack[side])
            table[row] /= table[row, enter]
            others = np.arange(len(table)) != row
            table[others] -= np.outer(table[others, enter], table[row])
            enter, base[side][row] = int(base[side][row]), enter
            side = 1 - side
            if enter == start:
                break
        else:
            continue
        points = [np.zeros(rows + columns) for _ in range(2)]
        for point, table, names in zip(points, tables, base, strict=True):
            point[names] = np.clip(table[:, -1], 0, None)
        ones, others_play = points[0][:rows], points[1][rows:]
        if ones.sum() > 0 and others_play.sum() > 0:
            yield Profile(game, (ones / ones.sum(), others_play / others_play.sum()))


def _leaves(table: Array, enter: int, slack: slice) -> int:
    """Return the row that leaves. The ties are broken always in the same way, to avoid cycles."""
    column = table[:, enter]
    rows = np.flatnonzero(column > 1e-10)
    keys = np.hstack([table[rows, -1:], table[rows, slack]]) / column[rows, None]
    for one in range(keys.shape[1]):
        keep = keys[:, one] <= keys[:, one].min() + 1e-12
        rows, keys = rows[keep], keys[keep]
    return int(rows[0])
