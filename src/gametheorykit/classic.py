"""The best known games."""

from __future__ import annotations

from collections.abc import Callable
from itertools import product

import numpy as np

from .game import Game


def prisoners_dilemma(
    temptation: float = 5, reward: float = 3, punishment: float = 1, sucker: float = 0
) -> Game:
    """Two people do better if both cooperate, but each one wins more by betraying."""
    if not temptation > reward > punishment > sucker:
        raise ValueError("temptation > reward > punishment > sucker")
    table = [[reward, sucker], [temptation, punishment]]
    return Game.symmetric(table, ["cooperate", "betray"])


def stag_hunt(stag: float = 4, hare: float = 3) -> Game:
    """Together they can hunt a stag. A hare is less, but it is safe."""
    if not stag > hare > 0:
        raise ValueError("stag > hare > 0")
    return Game.symmetric([[stag, 0], [hare, hare]], ["stag", "hare"])


def hawk_dove(value: float = 2, cost: float = 3) -> Game:
    """Two animals want the same thing. Two hawks fight, and two doves share."""
    table = [[(value - cost) / 2, value], [0, value / 2]]
    return Game.symmetric(table, ["hawk", "dove"])


def rock_paper_scissors(win: float = 1, lose: float = 1) -> Game:
    """Each one beats another. ``win`` is what the winner gets and ``lose`` what the other pays."""
    table = [[0, -lose, win], [win, 0, -lose], [-lose, win, 0]]
    return Game.symmetric(table, ["rock", "paper", "scissors"])


def matching_pennies() -> Game:
    """One player wants the same side of the coin, and the other one a different side."""
    return Game.zero_sum([[1, -1], [-1, 1]], [["heads", "tails"]] * 2)


def battle_of_the_sexes(best: float = 3, other: float = 2) -> Game:
    """Two people want to go together, but each one prefers a different place."""
    first, second = [[best, 0], [0, other]], [[other, 0], [0, best]]
    return Game(first, second, strategies=[["opera", "football"]] * 2)


def public_good(players: int = 4, factor: float = 1.6) -> Game:
    """Each one can give 1 to a common fund, that is multiplied and shared by all."""

    def payoff(given: int, gives: bool) -> float:
        return factor * given / players - gives

    return _by_count(players, ["give", "keep"], payoff)


def volunteer(players: int = 3, benefit: float = 2, cost: float = 1) -> Game:
    """One volunteer is enough for all, but it has a cost for that one."""

    def payoff(helpers: int, helps: bool) -> float:
        return benefit * (helpers > 0) - cost * helps

    return _by_count(players, ["help", "wait"], payoff)


def _by_count(players: int, names: list[str], payoff: Callable[[int, bool], float]) -> Game:
    """Return a game where only matters how many players take the first strategy."""
    if players < 2:
        raise ValueError("a game needs at least two players")
    tables = np.zeros((players, *[2] * players))
    for profile in product(range(2), repeat=players):
        for one, choice in enumerate(profile):
            tables[(one, *profile)] = payoff(profile.count(0), choice == 0)
    return Game(*tables, strategies=[names] * players)
