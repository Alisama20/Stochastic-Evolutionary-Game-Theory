"""What real people do in a game that they see for the first time, and how to learn it from data."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares
from scipy.special import softmax

from .game import Array, Game, Profile

NUMBERS = ("precision", "belief", "curve", "size", "team", "fairness")


@dataclass(frozen=True)
class People:
    r"""A model of what people do in a game that they see for the first time.

    There are two kinds of people. Some play for themselves, and some play for the team: they want
    a result that is good for all, and fair. A person thinks in some steps. What will the others
    do? They are like me, but they choose a bit more at random. Then the person takes what looks
    better, more or less often. The probability of a strategy is

    .. math:: p \propto \exp\left(\lambda\, v / d^{\,s}\right)

    where :math:`v` is what the person expects from it, and :math:`d` how different the strategies
    are.

    The values by default come from 93 460 decisions of 4673 people in 1208 games, with payoffs
    from 1 to 50 cents (Zhu, Peterson, Enke and Griffiths, 2025).

    Parameters
    ----------
    precision
        The number :math:`\lambda`. With 0 they choose at random.
    belief
        The precision that they expect of the others. It is much smaller: people think that the
        others make more mistakes than they do. With ``None`` it is the same as their own.
    curve
        The exponent of the payoffs. Below 1 the second euro is worth less than the first one.
    size
        The exponent :math:`s`. With 0 only the difference between two strategies matters. With 1
        only the proportion: 10 against 20 is as easy as 100 against 200.
    team
        The part of the people that play for the team.
    fairness
        How much the team dislikes that some win more than others. For two players it maximizes
        :math:`u_1 + u_2 - f\,|u_1 - u_2|`.
    steps
        How many steps they think. With 1 they believe that the others choose at random.
    unit
        How many cents is 1 in your payoffs. For a game in euros it is 100.

    Examples
    --------
    Two hunters can win 40 cents with a stag, if both go. A hare is always 30 cents.

    >>> hunt = Game.symmetric([[40, 0], [30, 30]], ["stag", "hare"])
    >>> print(People().play(hunt))
    player 1: stag 0.2892, hare 0.7108 (gets 24.67)
    player 2: stag 0.2892, hare 0.7108 (gets 24.67)
    """

    precision: float = 1.60
    belief: float | None = 0.356
    curve: float = 0.630
    size: float = 0.622
    team: float = 0.379
    fairness: float = 0.613
    steps: int = 2
    unit: float = 1.0

    def __post_init__(self) -> None:
        if self.steps < 0 or self.steps != int(self.steps):
            raise ValueError("the steps are a number like 0, 1 or 2")
        if not (self.curve > 0 and self.unit > 0):
            raise ValueError("the curve and the unit have to be positive")
        if not 0 <= self.team <= 1:
            raise ValueError("the team is a part of the people, from 0 to 1")

    @classmethod
    def level(cls, steps: int, precision: float) -> People:
        """Return the classic model of level k: selfish, and all make the same mistakes."""
        return cls(precision, belief=None, curve=1, size=0, team=0, fairness=0, steps=steps)

    def play(self, game: Game) -> Profile:
        """Return how often people choose each strategy."""
        return Profile(game, tuple(one[0] for one in self._play(game.payoffs[None])))

    def score(self, choices: Choices) -> Score:
        """Compare the model with what some people did."""
        loss = error = 0.0
        for group in choices.groups:
            for chances, counts in zip(self._play(group.payoffs), group.counts, strict=True):
                seen = counts.sum(axis=1) > 0
                chances, counts = chances[seen], counts[seen]
                loss -= float((counts * np.log(np.maximum(chances, 1e-300))).sum())
                shares = counts / counts.sum(axis=1, keepdims=True)
                error += float(((chances - shares) ** 2).mean(axis=1).sum())
        return Score(loss / choices.people, choices.random, choices.best, error / choices.seen)

    def _play(self, payoffs: Array) -> list[Array]:
        """Return the chances of each player in many games of the same shape."""
        cents = payoffs * self.unit
        own = np.sign(cents) * np.abs(cents) ** self.curve
        total = [np.zeros((len(own), size)) for size in own.shape[2:]]
        for part, values in ((1 - self.team, own), (self.team, None)):
            if part > 0:
                values = self._together(own) if values is None else values
                for one, chances in zip(total, self._think(values), strict=True):
                    one += part * chances
        return total

    def _together(self, own: Array) -> Array:
        """Return how much the team likes each result, the same for all the players."""
        many = own.shape[1]
        # In order, the distance between all the pairs only needs one sum.
        apart = np.moveaxis(np.sort(own, axis=1), 1, -1) @ (2.0 * np.arange(many) - many + 1)
        liked = own.mean(axis=1) - self.fairness * apart / (many * (many - 1))
        return np.repeat(liked[:, None], many, axis=1)

    def _think(self, values: Array) -> list[Array]:
        """Return the chances of each player when all are of the same kind."""
        chances = [np.full((len(values), size), 1 / size) for size in values.shape[2:]]
        belief = self.precision if self.belief is None else self.belief
        for step in range(1, self.steps + 1):
            precision = self.precision if step == self.steps else belief
            chances = [
                self._choose(values[:, i], chances, i, precision) for i in range(len(chances))
            ]
        return chances

    def _choose(self, values: Array, chances: list[Array], player: int, precision: float) -> Array:
        """Return what a player does if the others do this."""
        weights = np.ones((len(values), 1))
        for one in (one for i, one in enumerate(chances) if i != player):
            weights = (weights[:, :, None] * one[:, None, :]).reshape(len(values), -1)
        table = np.moveaxis(values, player + 1, 1).reshape(
            len(values), values.shape[player + 1], -1
        )
        mean = np.einsum("gak,gk->ga", table, weights)
        if self.size:
            mean = mean / _apart(table, weights)[:, None] ** self.size
        return np.asarray(softmax(precision * mean, axis=1))


def _apart(table: Array, weights: Array) -> Array:
    """Return how different two strategies are, on average over all the pairs."""
    many = table.shape[1]
    # In order, the distance between all the pairs only needs one sum.
    ranks = 2 * np.arange(many) - many + 1
    total = np.einsum("gak,a,gk->g", np.sort(table, axis=1), ranks, weights)
    pairs = max(many * (many - 1) / 2, 1)
    return np.where(total > 0, total / pairs, 1.0)


@dataclass(frozen=True)
class Score:
    """How well a model says what people do."""

    loss: float
    """Mean of :math:`-\\log p` of each decision. The smaller, the better."""
    random: float
    """The same if they chose at random."""
    best: float
    """The same for a model that is exact, estimated from the choices (Miller and Madow, 1955)."""
    error: float
    """Mean squared error of the shares, over strategies and games."""

    @property
    def share(self) -> float:
        """From 0, as bad as random, to 1, as good as it can be."""
        return (self.random - self.loss) / (self.random - self.best)

    def __str__(self) -> str:
        return f"loss {self.loss:.4f}, {self.share:.1%} of the way from random to the best"


@dataclass(frozen=True)
class _Group:
    """Games of the same shape."""

    payoffs: Array
    counts: list[Array]
    games: Array


class Choices:
    """How many people chose each strategy in some games.

    Parameters
    ----------
    games
        The games.
    counts
        For each game, one list for each player with how many people chose each strategy. If you
        did not look at a player it is ``None``.

    Examples
    --------
    >>> hunt = Game([[4, 0], [3, 3]], [[4, 3], [0, 3]])
    >>> seen = Choices([hunt], [([30, 10], None)])
    >>> seen.people
    40
    """

    def __init__(self, games: Sequence[Game], counts: Sequence[Sequence[ArrayLike | None]]) -> None:
        self.games = list(games)
        if not self.games or len(self.games) != len(counts):
            raise ValueError("each game needs its counts")
        self.counts: list[list[Array]] = []
        for game, each in zip(self.games, counts, strict=True):
            if len(each) != len(game.shape):
                raise ValueError("each player needs a list of counts, or None")
            tables = [
                np.zeros(size) if one is None else np.array(one, dtype=float)
                for size, one in zip(game.shape, each, strict=True)
            ]
            if any(one.shape != (n,) for one, n in zip(tables, game.shape, strict=True)):
                raise ValueError("each strategy needs one count")
            if any((one < 0).any() or not np.isfinite(one).all() for one in tables):
                raise ValueError("the counts cannot be negative")
            self.counts.append(tables)
        self.groups = list(self._groups())
        used = [one for each in self.counts for one in each if one.sum() > 0]
        if not used:
            raise ValueError("nobody chose anything")
        self.seen = len(used)
        total = sum(float(one.sum()) for one in used)
        self.people = round(total) if abs(total - round(total)) < 1e-6 else total
        self.random = sum(float(one.sum()) * np.log(len(one)) for one in used) / total
        best = -sum(float(one[one > 0] @ np.log(one[one > 0] / one.sum())) for one in used)
        # The shares of a few people are not the real ones, and their entropy is too small.
        few = sum(np.count_nonzero(one) - 1 for one in used) / 2
        self.best = float((best + few) / total)

    def __len__(self) -> int:
        return len(self.games)

    def only(self, which: ArrayLike) -> Choices:
        """Return some of the games, with their numbers or with a mask."""
        keep = np.arange(len(self))[np.asarray(which)]
        return Choices([self.games[k] for k in keep], [self.counts[k] for k in keep])

    def _groups(self) -> Iterator[_Group]:
        shapes = [game.shape for game in self.games]
        for shape in dict.fromkeys(shapes):
            which = np.array([k for k, one in enumerate(shapes) if one == shape])
            payoffs = np.stack([self.games[k].payoffs for k in which])
            counts = [np.stack([self.counts[k][i] for k in which]) for i in range(len(shape))]
            yield _Group(payoffs, counts, which)


@dataclass(frozen=True)
class Fit:
    """The model that explains better what some people did."""

    people: People
    errors: dict[str, float]
    """Standard error of each number that was free. The games are the sample, so it also counts
    that the model is not perfect."""
    score: Score

    def __str__(self) -> str:
        lines = [
            f"{name:<10}{getattr(self.people, name):8.3f} +- {error:.3f}"
            for name, error in self.errors.items()
        ]
        return "\n".join([*lines, str(self.score)])


def fit(choices: Choices, start: People | None = None, free: Sequence[str] = NUMBERS) -> Fit:
    """Find the people that explain some choices, with the maximum likelihood.

    Parameters
    ----------
    choices
        What they did.
    start
        The first guess. The numbers that are not free stay like here.
    free
        The names of the numbers to find.
    """
    start = start or People()
    free = tuple(free)
    if not free or not set(free) <= set(NUMBERS):
        raise ValueError(f"the numbers that can be free are {', '.join(NUMBERS)}")
    if start.belief is None and "belief" in free:
        start = replace(start, belief=start.precision)
    first = np.array([getattr(start, name) for name in free], dtype=float)
    low = [{"curve": 0.02, "team": 0.0}.get(name, -np.inf) for name in free]
    high = [1.0 if name == "team" else np.inf for name in free]

    def people(numbers: Array) -> People:
        changes: dict[str, Any] = dict(zip(free, map(float, numbers), strict=True))
        return replace(start, **changes)

    def residuals(numbers: Array) -> Array:
        return np.concatenate([one for one, _ in _deviances(people(numbers), choices)])

    size = np.maximum(np.abs(first), 0.1)
    found = least_squares(residuals, first, x_scale=size, bounds=(low, high), max_nfev=200)
    if not found.success:
        raise RuntimeError("the fit did not end, try with another start or with less free numbers")
    best = people(found.x)
    games = np.concatenate([one for _, one in _deviances(best, choices)])
    # Each game is one piece of evidence, with all its players and strategies.
    slopes = np.zeros((len(choices), len(free)))
    np.add.at(slopes, games, found.jac * found.fun[:, None])
    inverse = np.linalg.pinv(found.jac.T @ found.jac)
    errors = np.sqrt(np.diag(inverse @ (slopes.T @ slopes) @ inverse))
    return Fit(best, dict(zip(free, map(float, errors), strict=True)), best.score(choices))


def cross_validate(
    choices: Choices,
    start: People | None = None,
    free: Sequence[str] = NUMBERS,
    parts: int = 10,
    seed: int = 0,
) -> Score:
    """Return the score in games that were not used in the fit.

    The games are divided in parts, and each part is explained with a fit of all the others.
    """
    if not 2 <= parts <= len(choices):
        raise ValueError("the parts go from 2 to the number of games")
    part = np.random.default_rng(seed).permutation(len(choices)) % parts
    loss = error = 0.0
    for one in range(parts):
        rest, test = choices.only(part != one), choices.only(part == one)
        score = fit(rest, start, free).people.score(test)
        loss += score.loss * test.people
        error += score.error * test.seen
    return Score(loss / choices.people, choices.random, choices.best, error / choices.seen)


def _deviances(people: People, choices: Choices) -> Iterator[tuple[Array, Any]]:
    """Return numbers whose squares add to the deviance, and the game of each one."""
    for group in choices.groups:
        for chances, counts in zip(people._play(group.payoffs), group.counts, strict=True):
            expected = np.maximum(chances, 1e-300) * counts.sum(axis=1, keepdims=True)
            ratio = np.where(counts > 0, counts / np.where(expected > 0, expected, 1), 1)
            each = 2 * (counts * np.log(ratio) - counts + expected)
            signs = np.sign(counts - expected)
            yield (
                (signs * np.sqrt(np.maximum(each, 0))).ravel(),
                np.repeat(group.games, counts.shape[1]),
            )
