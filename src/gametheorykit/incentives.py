"""How much to pay so that people choose what you want."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .game import Array, Game, Profile
from .people import People

POOL = 100
Look = Callable[[Array], tuple[Array, Array]]


@dataclass(frozen=True)
class Incentives:
    """A promise that changes a game."""

    payments: tuple[Array, ...]
    """What each player receives in each result of the game."""
    profile: Profile
    """What people do in the new game."""
    cost: float
    """What you pay on average."""


def incentives(
    game: Game,
    goal: Sequence[str | int | None],
    chance: float = 0.8,
    people: People | None = None,
    limit: float | None = None,
) -> Incentives:
    """Return the cheapest promise that makes people choose something.

    You can pay a player that does what you want, and the payment can depend on what the others
    do. In the theory of rational players it is enough that the goal is an equilibrium, and
    people do not always go there.

    Parameters
    ----------
    game
        A game with any number of players. The payments have the same units.
    goal
        The strategy that you want for each player, or ``None`` if it is the same for you.
    chance
        How often each player has to choose it, at least.
    people
        The model of the players.
    limit
        The largest payment. By default it is twice the difference between the largest and the
        smallest payoff of the game.

    Examples
    --------
    >>> from gametheorykit import classic
    >>> hunt = classic.stag_hunt()
    >>> found = incentives(hunt, ["stag", "stag"], chance=0.9, people=People(unit=10))
    >>> round(float(found.profile[0][0]), 3)
    0.9
    """
    people = people or People()
    if len(goal) != len(game.shape):
        raise ValueError(f"the game has {len(game.shape)} players")
    if not 0 < chance < 1:
        raise ValueError("the chance is between 0 and 1")
    wanted = {
        player: game.strategies[player].index(one) if isinstance(one, str) else int(one)
        for player, one in enumerate(goal)
        if one is not None
    }
    if not wanted:
        raise ValueError("at least one player needs a goal")
    size = 2 * float(np.ptp(game.payoffs)) if limit is None else float(limit)
    if not size > 0:
        raise ValueError("the limit has to be positive")
    # A payment for each result where the player does what you want.
    where = np.zeros(game.payoffs.shape, dtype=bool)
    for player, one in wanted.items():
        np.moveaxis(where[player], player, 0)[one] = True
    alone = np.ones(game.payoffs.shape, dtype=bool)
    for player, one in wanted.items():
        for other in range(len(game.shape)):
            if other != player:
                np.moveaxis(alone[other], player, 0)[np.arange(game.shape[player]) != one] = False
    prize = alone[where]  # all the others do it too
    total = len(prize)

    def look(numbers: Array) -> tuple[Array, Array]:
        """Return the cost of many promises, and how much more often than necessary they do it."""
        tables = np.zeros((len(numbers), *game.payoffs.shape))
        tables[:, where] = numbers
        chances = people._play(game.payoffs + size * tables)
        margins = np.stack([chances[i][:, one] - chance for i, one in wanted.items()], axis=1)
        means = tables
        for one in reversed(chances):
            means = np.einsum("g...a,ga->g...", means, one)
        return means.sum(axis=1), margins

    best = np.zeros(total)
    if look(best[None])[1].min() < 0:
        # Pay always, only if the others do it too (a prize), or only if they do not (insurance).
        rays = np.array([ray for ray in (np.ones(total), prize, ~prize) if ray.any()], dtype=float)
        best = _cheapest(look, rays)
    tables = np.zeros(game.payoffs.shape)
    tables[where] = size * best
    changed = Game(*(game.payoffs + tables), strategies=game.strategies, players=game.players)
    cost = size * float(look(best[None])[0][0])
    return Incentives(tuple(tables), people.play(changed), cost)


def _cheapest(look: Look, rays: Array) -> Array:
    """Return the cheapest promise that is enough. The numbers go from 0 to 1."""
    luck = np.random.default_rng(0)

    def keep(many: Array) -> tuple[Array, Array]:
        cost, margins = look(many)
        cost = np.where(margins.min(axis=1) >= 0, cost, np.inf)
        order = np.argsort(cost, kind="stable")[:POOL]
        return many[order], cost[order]

    sizes = np.geomspace(1e-3, 1, 200)
    pool, cost = keep(np.concatenate([sizes[:, None] * ray for ray in rays]))
    if cost[0] == np.inf:
        raise ValueError("people do not do it so often, try with a larger limit")
    # Differential evolution. A larger insurance can be cheaper, because it is paid less often, so
    # there can be several valleys.
    for _ in range(300):
        good = pool[cost < np.inf]
        one, two, three = good[luck.integers(len(good), size=(3, POOL))]
        new = one + luck.uniform(0, 1, (POOL, 1)) * (two - three)
        new *= np.exp(luck.normal(scale=luck.choice([1e-4, 1e-2, 0.3], (POOL, 1)), size=new.shape))
        new[luck.random(new.shape) < 0.1 * luck.integers(0, 2, (POOL, 1))] = 0
        pool, cost = keep(np.concatenate([pool, np.clip(new, 0, 1)]))
        if len(good) == POOL and cost[-1] - cost[0] < 1e-7 * cost[0]:
            break
    return np.asarray(pool[0])
