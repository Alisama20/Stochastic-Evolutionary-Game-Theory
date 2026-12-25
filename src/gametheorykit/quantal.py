"""Players that make mistakes: the more expensive a mistake is, the less they make it."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .game import Array, Game, Profile, _against


def quantal_response(game: Game, precision: float) -> Profile:
    r"""Return the quantal response equilibrium, a good model of real people.

    Each player prefers what gives more, but not always takes it. The probability of a strategy
    grows with what it gives, :math:`p \propto e^{\lambda u}`, and all the players know it.

    Parameters
    ----------
    game
        A game with any number of players.
    precision
        The number :math:`\lambda`, in 1/(units of the payoffs). With 0 the players choose at
        random, and when it grows the result is an equilibrium of Nash.

    Examples
    --------
    >>> from gametheorykit import classic
    >>> game = classic.prisoners_dilemma()
    >>> for precision in (0, 1, 5):
    ...     print(quantal_response(game, precision)[0].round(3))
    [0.5 0.5]
    [0.227 0.773]
    [0.006 0.994]
    """
    if not precision >= 0:
        raise ValueError("the precision cannot be negative")
    size = float(max(np.ptp(table) for table in game.payoffs)) or 1.0
    return next(_path(game, size, precision * size))


def without_mistakes(game: Game) -> Profile:
    """Follow the quantal response equilibria until nobody makes mistakes."""
    size = float(max(np.ptp(table) for table in game.payoffs)) or 1.0
    best = None
    for step, found in enumerate(_path(game, size, None)):
        regret = found.regret / size
        for least in (1e-2, 1e-4, 1e-7) if regret < 1e-2 else ():
            exact = _polish(found, least)
            if exact is not None and exact.regret / size < 1e-10:
                return exact
        best = found
        if step > 5000 or regret < 1e-9:
            break
    if best is None or best.regret / size > 1e-6:
        raise RuntimeError("no equilibrium was found")
    return best


def _path(game: Game, size: float, target: float | None) -> Iterator[Profile]:
    """Follow the equilibria from the random one, by the length of the curve."""
    tables = game.payoffs / size
    ends = np.cumsum(game.shape)
    starts = ends - game.shape
    many = int(ends[-1])
    players = np.repeat(np.arange(len(game.shape)), game.shape)
    firsts = np.isin(np.arange(many), starts)

    def equations(point: Array) -> tuple[Array, Array]:
        """Return what has to be zero, and its slope. The last number is the precision."""
        logs, precision = point[:-1], point[-1]
        chances = np.exp(logs)
        parts = [chances[a:b] for a, b in zip(starts, ends, strict=True)]
        gains = np.concatenate([_against(t, parts, (i,)) for i, t in enumerate(tables)])
        value = logs - logs[starts[players]] - precision * (gains - gains[starts[players]])
        slope = np.zeros((many, many + 1))
        slope[:, :-1] = np.eye(many) - np.eye(many)[starts[players]]
        slope[:, -1] = gains[starts[players]] - gains
        for i, table in enumerate(tables):
            for j in range(len(tables)):
                if i != j:
                    both = _against(table, parts, (i, j))
                    both = both if i < j else both.T
                    rows, columns = slice(starts[i], ends[i]), slice(starts[j], ends[j])
                    slope[rows, columns] -= precision * (both - both[0]) * parts[j]
        value[firsts] = [one.sum() - 1 for one in parts]
        slope[firsts] = 0
        for row, a, b in zip(starts, starts, ends, strict=True):
            slope[row, a:b] = chances[a:b]
        return value, slope

    def profile(point: Array) -> Profile:
        chances = np.exp(point[:-1])
        parts = [chances[a:b] / chances[a:b].sum() for a, b in zip(starts, ends, strict=True)]
        return Profile(game, tuple(parts))

    point = np.append(-np.log(np.repeat(game.shape, game.shape).astype(float)), 0.0)
    if target == 0:
        yield profile(point)
        return
    along = np.linalg.svd(equations(point)[1])[2][-1]
    along = along * np.sign(along[-1])  # the precision has to grow at the beginning
    length = 0.1
    while length > 1e-10:
        new = point + length * along
        last = target is not None and new[-1] >= target
        if last:
            new = point + along * (target - point[-1]) / along[-1]
        for turn in range(8):
            value, slope = equations(new)
            if last:  # the precision is known, so it does not change
                move = np.append(np.linalg.lstsq(slope[:, :-1], -value, rcond=None)[0], 0.0)
            else:
                move = np.linalg.lstsq(slope, -value, rcond=None)[0]
            if turn == 0 and np.abs(move).max() > 0.5:
                break
            new = new + move
            if np.abs(move).max() < 1e-11 * (1 + np.abs(new).max()):
                break
        good = 0 < turn < 7 and np.abs(move).max() < 1e-8
        after = np.linalg.svd(equations(new)[1])[2][-1] if good else along
        turned = float(after @ along)
        if not good or (abs(turned) < 0.8 and not last):
            length /= 3
            continue
        point, along = new, after * np.sign(turned)
        if target is None or last:
            yield profile(point)
        if last:
            return
        length *= 1.6 if turn < 3 else 1.0
    raise RuntimeError("the path of the equilibria was lost")


def _polish(near: Profile, least: float) -> Profile | None:
    """Return the exact equilibrium near a profile, without the strategies that are rare."""
    game = near.game
    played = [np.flatnonzero(one > least * one.max()) for one in near.strategies]
    small = game.restrict(*[list(map(int, one)) for one in played])
    parts = [one[k] / one[k].sum() for one, k in zip(near.strategies, played, strict=True)]
    ends = np.cumsum(small.shape)
    starts, many = ends - small.shape, int(ends[-1])
    players = len(small.shape)
    for _ in range(30):
        # The strategies that are played have to give the same, and the probabilities add to 1.
        gains = [_against(table, parts, (i,)) for i, table in enumerate(small.payoffs)]
        value = np.zeros(many + players)
        slope = np.zeros((many + players, many + players))
        for i, table in enumerate(small.payoffs):
            rows = slice(starts[i], ends[i])
            value[rows] = gains[i] - gains[i] @ parts[i]
            slope[rows, many + i] = -1
            slope[many + i, rows] = 1
            value[many + i] = parts[i].sum() - 1
            for j in range(players):
                if i != j:
                    both = _against(table, parts, (i, j))
                    slope[rows, starts[j] : ends[j]] = both if i < j else both.T
        move = np.linalg.lstsq(slope, -value, rcond=None)[0]
        if np.abs(move[:many]).max() > 1:
            return None
        parts = [one + move[a:b] for one, a, b in zip(parts, starts, ends, strict=True)]
        if np.abs(move[:many]).max() < 1e-14:
            break
    if min(one.min() for one in parts) < 0:
        return None
    found = []
    for size, one, k in zip(game.shape, parts, played, strict=True):
        whole = np.zeros(size)
        whole[k] = one / one.sum()
        found.append(whole)
    return Profile(game, tuple(found))
