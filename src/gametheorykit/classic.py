"""The best known games."""

from __future__ import annotations

from collections.abc import Callable
from itertools import product

import numpy as np

from .game import Game
from .tree import Luck, Tree, Turn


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


def ultimatum(euros: int = 10, step: int = 1) -> Tree:
    """One player offers a part of the money. If the other one says no, both get nothing."""
    if not 0 < step <= euros:
        raise ValueError("step has to be between 1 and all the money")

    def answer(offer: int) -> Turn:
        return Turn("responder", {"yes": (euros - offer, offer), "no": (0, 0)})

    offers = range(0, euros + 1, step)
    return Tree(Turn("proposer", {f"offer {one}": answer(one) for one in offers}))


def centipede(moves: int = 4, large: float = 0.4, small: float = 0.1) -> Tree:
    """Two players can take the larger part of the money, or pass and let all of it double."""
    if moves < 1:
        raise ValueError("there has to be at least one move")

    def end(turn: int) -> tuple[float, float]:
        both = (large * 2**turn, small * 2**turn)
        return both if turn % 2 == 0 else both[::-1]

    after: Turn | tuple[float, float] = end(moves)
    for turn in reversed(range(moves)):
        after = Turn(["first", "second"][turn % 2], {"take": end(turn), "pass": after})
    assert isinstance(after, Turn)
    return Tree(after, players=["first", "second"][: max(2, moves)])


def poker() -> Tree:
    """Three cards, one for each player, and only one bet: the poker of Kuhn."""
    cards = ("jack", "queen", "king")

    def show(mine: str, other: str, chips: int) -> tuple[int, int]:
        won = chips if cards.index(mine) > cards.index(other) else -chips
        return won, -won

    def hand(one: str, two: str) -> Turn:
        call = {"fold": (1, -1), "call": show(one, two, 2)}
        last = {"fold": (-1, 1), "call": show(one, two, 2)}
        first = Turn("first", last, sees=f"{one}, check, bet")
        checked = Turn("second", {"check": show(one, two, 1), "bet": first}, sees=f"{two}, check")
        bet = Turn("second", call, sees=f"{two}, bet")
        return Turn("first", {"check": checked, "bet": bet}, sees=one)

    deals = [(one, two) for one in cards for two in cards if one != two]
    return Tree(Luck({f"{one}, {two}": (1 / 6, hand(one, two)) for one, two in deals}))
