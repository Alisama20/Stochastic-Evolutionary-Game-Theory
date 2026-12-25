"""Players that make mistakes: the more expensive a mistake is, the less they make it."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import overload

import numpy as np

from .game import Array, Game, Profile, _against
from .tree import Plan, Tree, gains


@overload
def quantal_response(game: Game, precision: float) -> Profile: ...
@overload
def quantal_response(game: Tree, precision: float) -> Plan: ...
def quantal_response(game: Game | Tree, precision: float) -> Profile | Plan:
    r"""Return the quantal response equilibrium, a good model of real people.

    Each player prefers what gives more, but not always takes it. The probability of a strategy
    grows with what it gives, :math:`p \propto e^{\lambda u}`, and all the players know it. In a
    game in turns the players make the mistakes in each turn, and not when they make their plan.

    Parameters
    ----------
    game
        A game with any number of players, as a table or in turns.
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
    if isinstance(game, Tree):
        size = float(np.ptp(game.payoffs, axis=0).max()) or 1.0
        logs = next(_follow(_moves(game), _in_turns(game, size), precision * size))
        return Plan(game, np.exp(logs))
    size = float(max(np.ptp(table) for table in game.payoffs)) or 1.0
    logs = next(_follow(game.shape, _in_a_table(game, size), precision * size))
    return _profile(game, logs)


def without_mistakes(game: Game) -> Profile:
    """Follow the quantal response equilibria until nobody makes mistakes."""
    size = float(max(np.ptp(table) for table in game.payoffs)) or 1.0
    best = None
    for step, logs in enumerate(_follow(game.shape, _in_a_table(game, size), None)):
        found = _profile(game, logs)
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


def without_threats(tree: Tree) -> Plan:
    """Follow the mistakes in each turn until there are none.

    All the turns are reached until the end, so nobody can win with an empty threat.
    """
    size = float(np.ptp(tree.payoffs, axis=0).max()) or 1.0
    shape, model = _moves(tree), _in_turns(tree, size)
    best: Plan | None = None
    path = _follow(shape, model, None)
    for _ in range(3000):
        logs = next(path, None)
        if logs is None:
            break
        for least in (1e-1, 1e-3, 1e-6):
            exact = _exact(tree, shape, logs, least, model)
            if exact is not None and (best is None or exact.regret < best.regret):
                best = exact
        if best is not None and best.regret < 1e-13 * size:
            break
    if best is None or best.regret > 1e-8 * size:
        raise RuntimeError("no equilibrium was found")
    return best


#: From the logarithms of the probabilities, what each strategy gives and its slope.
_Model = Callable[[Array], tuple[Array, Array]]


def _in_a_table(game: Game, size: float) -> _Model:
    tables = game.payoffs / size
    ends = np.cumsum(game.shape)
    starts = ends - game.shape
    many = int(ends[-1])

    def model(logs: Array) -> tuple[Array, Array]:
        chances = np.exp(logs)
        parts = [chances[a:b] for a, b in zip(starts, ends, strict=True)]
        slope = np.zeros((many, many))
        for i, table in enumerate(tables):
            for j in range(len(tables)):
                if i != j:
                    both = _against(table, parts, (i, j))
                    both = both if i < j else both.T
                    slope[starts[i] : ends[i], starts[j] : ends[j]] = both * parts[j]
        return np.concatenate([_against(t, parts, (i,)) for i, t in enumerate(tables)]), slope

    return model


def _in_turns(tree: Tree, size: float) -> _Model:
    def model(logs: Array) -> tuple[Array, Array]:
        found, slope = gains(tree, logs)
        return found / size, slope / size

    return model


def _moves(tree: Tree) -> tuple[int, ...]:
    return tuple(len(place.moves) for place in tree.places)


def _profile(game: Game, logs: Array) -> Profile:
    ends = np.cumsum(game.shape)
    parts = [np.exp(logs[b - size : b]) for size, b in zip(game.shape, ends, strict=True)]
    return Profile(game, tuple(one / one.sum() for one in parts))


def _follow(shape: Sequence[int], model: _Model, target: float | None) -> Iterator[Array]:
    """Follow the equilibria from the random one, by the length of the curve.

    Each part of ``shape`` is someone that chooses. It gives the logarithms of the probabilities.
    """
    ends = np.cumsum(shape)
    starts = ends - np.array(shape)
    many = int(ends[-1])
    first = np.repeat(starts, shape)

    def equations(point: Array) -> tuple[Array, Array]:
        """Return what has to be zero, and its slope. The last number is the precision."""
        logs, precision = point[:-1], point[-1]
        gives, change = model(logs)
        value = logs - logs[first] - precision * (gives - gives[first])
        slope = np.zeros((many, many + 1))
        slope[:, :-1] = np.eye(many) - np.eye(many)[first] - precision * (change - change[first])
        slope[:, -1] = gives[first] - gives
        chances = np.exp(logs)
        slope[starts] = 0
        for a, b in zip(starts, ends, strict=True):
            value[a] = chances[a:b].sum() - 1
            slope[a, a:b] = chances[a:b]
        return value, slope

    point = np.append(-np.log(np.repeat(shape, shape).astype(float)), 0.0)
    if target == 0:
        yield point[:-1]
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
        good = 0 < turn < 7 and np.abs(move).max() < 1e-8 * (1 + 1e-2 * np.abs(new).max())
        after = np.linalg.svd(equations(new)[1])[2][-1] if good else along
        turned = float(after @ along)
        if not good or (abs(turned) < 0.8 and not last):
            length /= 3
            continue
        point, along = new, after * np.sign(turned)
        if target is None or last:
            yield point[:-1]
        if last:
            return
        length *= 1.6 if turn < 3 else 1.0
    if target is not None:
        raise RuntimeError("the path of the equilibria was lost")


def _exact(
    tree: Tree, shape: Sequence[int], logs: Array, least: float, model: _Model
) -> Plan | None:
    """Return the equilibrium near some probabilities, or nothing if there is not one yet."""
    ends = np.cumsum(shape)
    starts = ends - np.array(shape)
    first = np.repeat(starts, shape)
    top = np.maximum.reduceat(logs, starts)
    played = logs > np.repeat(top, shape) + np.log(least)
    at = np.flatnonzero(played)
    group = np.searchsorted(starts, at, side="right") - 1
    now = logs.copy()
    # The moves that are not played are only a few mistakes: enough to know where the others are.
    for _ in range(30):
        gives, change = model(now)
        value = np.zeros(len(at) + len(shape))
        slope = np.zeros((len(value), len(value)))
        chances = np.exp(now[at])
        values = np.array(
            [gives[a:b][played[a:b]].mean() for a, b in zip(starts, ends, strict=True)]
        )
        value[: len(at)] = gives[at] - values[group]
        slope[: len(at), : len(at)] = change[np.ix_(at, at)]
        slope[np.arange(len(at)), len(at) + group] = -1
        slope[len(at) + group, np.arange(len(at))] = chances
        value[len(at) :] = np.bincount(group, chances, len(shape)) - 1
        move = np.linalg.lstsq(slope, -value, rcond=None)[0][: len(at)]
        if np.abs(move).max() > 1:
            return None
        now[at] += move
        if np.abs(move).max() < 1e-13:
            break
    gives, _ = model(now)
    best = np.maximum.reduceat(gives, starts)
    # In a turn that is almost never reached a player can doubt until the end, because the doubt
    # goes away as 1 / precision. The regret at the end has no such margin.
    if (gives[at] < best[group] - 1e-5).any():
        return None
    whole = np.where(played, np.exp(now), 0.0)
    whole /= np.add.reduceat(whole, starts)[np.searchsorted(starts, first, side="right") - 1]
    return Plan(tree, whole)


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
