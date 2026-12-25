"""Populations that evolve: the strategies that win more have more children."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import expit

from .chains import Walk, balance, is_connected
from .game import Array, Game

RULES = ("moran", "fermi")


@dataclass(frozen=True)
class Fixation:
    """What happens to a new strategy. With several games, one value for each game at the start."""

    probability: Array
    """Probability that all the population ends with the new strategy."""
    time: Array
    """Mean time until then, when it happens, in generations."""
    decision: Array
    """Mean time until one of the two strategies disappears, in generations."""


@dataclass(frozen=True)
class Trajectory:
    """The evolution of some populations."""

    time: Array
    """In generations."""
    counts: Array
    """How many play each strategy: ``counts[time, population, strategy]``."""
    games: Array
    """The game that is played: ``games[time, population]``."""


class Population:
    """A population of fixed size where everyone plays with everyone.

    In each step one individual has a child, or is copied, and another one disappears. The results
    are exact, without simulations, also if the game changes with time.

    Parameters
    ----------
    games
        A symmetric game, or its table, or a list of them if the environment changes.
    size
        Number of individuals.
    selection
        How much the payoffs matter. With 0 all is luck.
    rule
        With ``"moran"`` the individuals have children in proportion to ``exp(selection * payoff)``.
        With ``"fermi"`` one compares itself with another, and copies it with the probability
        ``1 / (1 + exp(-selection * difference))``.
    switching
        ``switching[a, b]`` is the probability that the game ``a`` changes to ``b`` after a step.
    mutation
        Probability that a child has another strategy, at random.

    Examples
    --------
    One individual that betrays among 50 that cooperate:

    >>> from gametheorykit import classic
    >>> population = Population(classic.prisoners_dilemma(), size=50, selection=0.1)
    >>> found = population.fixation("betray", among="cooperate")
    >>> print(f"{found.probability:.3f}, in {found.time:.0f} generations")
    0.178, in 32 generations
    """

    def __init__(
        self,
        games: Game | ArrayLike | Sequence[Game],
        size: int,
        selection: float = 1.0,
        *,
        rule: str = "moran",
        switching: ArrayLike | None = None,
        mutation: float = 0.0,
    ) -> None:
        listed: Sequence[Any] = [games]
        if isinstance(games, (list, tuple)) and isinstance(games[0], Game):
            listed = games
        self.games = [one if isinstance(one, Game) else Game.symmetric(one) for one in listed]
        self.strategies = self.games[0].strategies[0]
        if not all(one.is_symmetric for one in self.games):
            raise ValueError("a population needs symmetric games")
        if any(one.strategies[0] != self.strategies for one in self.games):
            raise ValueError("all the games need the same strategies")
        if size < 2:
            raise ValueError("a population needs at least two individuals")
        if not selection >= 0:
            raise ValueError("the selection cannot be negative")
        if rule not in RULES:
            raise ValueError(f"the rule is one of {', '.join(RULES)}")
        if not 0 <= mutation <= 1:
            raise ValueError("the mutation is a probability")
        if switching is None:
            if len(self.games) > 1:
                raise ValueError("several games need the probabilities of switching")
            switching = [[1.0]]
        self.switching = np.array(switching, dtype=float)
        if self.switching.shape != (len(self.games),) * 2:
            raise ValueError("switching needs one row and one column for each game")
        if (self.switching < 0).any() or np.abs(self.switching.sum(axis=1) - 1).max() > 1e-9:
            raise ValueError("each row of switching has to add to 1")
        self.size, self.selection, self.rule, self.mutation = size, selection, rule, mutation

    def fixation(self, new: str | int, among: str | int, count: int = 1) -> Fixation:
        """Return what happens to ``count`` individuals with a new strategy, without mutations."""
        if not 0 < count < self.size:
            raise ValueError("there have to be some individuals of both strategies")
        up, down = self._rates(new, among, mutation=0.0)
        many = len(self.games)
        # The walk ends when one of the strategies disappears.
        wins = np.zeros((self.size - 1, many))
        wins[-1] = up[-2]
        out = wins.copy()
        out[0] += down[1]
        steps = self._steps(up, down)[many:-many]
        jumps = np.arange(steps.shape[1]) - steps.shape[1] // 2
        ends = np.arange(len(steps))[:, None] + jumps
        walk = Walk(np.where((ends >= 0) & (ends < len(steps)), steps, 0), out.ravel())
        chance = walk.solve(wins.ravel())
        time = walk.solve(chance)
        decision = walk.solve(np.ones_like(chance))
        here = slice((count - 1) * many, count * many)
        chance, time, decision = chance[here], time[here], decision[here]
        with np.errstate(invalid="ignore"):
            time = time / chance
        found = (np.squeeze(one)[()] for one in (chance, time / self.size, decision / self.size))
        return Fixation(*found)

    def stationary(self) -> Array:
        """Return how likely each number of individuals of the first strategy is, after a long time.

        It is for two strategies, and it needs mutations. With several games there is one row for
        each game, and all of them add to 1.
        """
        if len(self.strategies) != 2:
            raise ValueError("this is for two strategies: use long_run or simulate")
        if self.mutation == 0:
            raise ValueError("without mutations one strategy disappears: use fixation")
        self._check_games()
        steps = self._steps(*self._rates(0, 1, self.mutation))
        found = Walk(steps, np.zeros(len(steps))).balance()
        return np.asarray(np.squeeze(found.reshape(-1, len(self.games)).T))

    def long_run(self) -> Array:
        """Return the fraction of the time that each strategy wins, when mutations are very rare.

        Then a new strategy disappears, or takes all the population, before the next mutation.
        """
        self._check_games()
        size = len(self.strategies)
        weather = balance(self.switching)
        steps = np.zeros((size, size))
        for old in range(size):
            for new in range(size):
                if new != old:
                    chance = np.atleast_1d(self.fixation(new, old).probability)
                    steps[old, new] = weather @ chance / (size - 1)
        return balance(steps)

    def simulate(
        self,
        start: ArrayLike,
        generations: float,
        *,
        runs: int = 1,
        game: int = 0,
        seed: int | np.random.Generator | None = None,
    ) -> Trajectory:
        """Follow some populations from the same start, and look at them once each generation.

        Parameters
        ----------
        start
            How many individuals play each strategy at the beginning.
        generations
            How long. A generation has as many steps as individuals.
        runs
            Number of populations.
        game
            The game at the beginning.
        seed
            Seed of the random numbers.
        """
        first = np.array(start)
        if first.shape != (len(self.strategies),) or (first < 0).any() or first.sum() != self.size:
            raise ValueError(
                f"the start needs one number for each strategy, that add to {self.size}"
            )
        random = np.random.default_rng(seed)
        tables = np.stack([one.payoffs[0] for one in self.games])
        own = np.diagonal(tables, axis1=1, axis2=2)
        changes = np.cumsum(self.switching, axis=1)
        counts = np.tile(first, (runs, 1))
        games = np.full(runs, game)
        looks = int(np.ceil(generations)) + 1
        seen = np.zeros((looks, *counts.shape), dtype=int)
        played = np.zeros((looks, runs), dtype=int)
        seen[0], played[0] = counts, games
        for look in range(1, looks):
            # Without mutations, a population with only one strategy does not change.
            alive = np.arange(runs)
            if self.mutation == 0:
                alive = np.flatnonzero((counts > 0).sum(axis=1) > 1)
            for luck in random.random((self.size, 5, len(alive))):
                now, table = counts[alive], tables[games[alive]]
                payoffs = np.einsum("rab,rb->ra", table, now) - own[games[alive]]
                gone, child = self._change(self.selection * payoffs / (self.size - 1), now, luck)
                counts[alive, gone] -= 1
                counts[alive, child] += 1
                if len(self.games) > 1:
                    draw = random.random(runs)[:, None]
                    games = np.minimum((draw >= changes[games]).sum(axis=1), len(self.games) - 1)
            seen[look], played[look] = counts, games
        return Trajectory(np.arange(looks, dtype=float), seen, played)

    def _change(self, logs: Array, counts: Any, luck: Array) -> tuple[Any, Any]:
        """Return the strategy of the one who disappears, and of the new one."""
        gone = _pick(counts, luck[0])
        mutant = luck[2] < self.mutation
        if self.rule == "moran":
            logs = np.where(counts > 0, logs, -np.inf)
            logs = logs - logs.max(axis=1, keepdims=True)  # to avoid very large numbers
            child = _pick(counts * np.exp(logs), luck[1])
        else:
            child = _pick(counts, luck[1])
            every = np.arange(len(counts))
            chance = _logistic(logs[every, child] - logs[every, gone])
            child = np.where((luck[4] < chance) & ~mutant, child, gone)
        size = len(self.strategies)
        if size > 1:
            other = (luck[3] * (size - 1)).astype(int) + 1
            child = np.where(mutant, (child + other) % size, child)
        return gone, child

    def _rates(self, new: str | int, among: str | int, mutation: float) -> tuple[Array, Array]:
        """Return the chances of one more and of one less, for each count and game."""
        a, b = (self._index(one) for one in (new, among))
        if a == b:
            raise ValueError("the two strategies are the same")
        count = np.arange(self.size + 1)[:, None]
        rest = self.size - count
        tables = np.stack([one.payoffs[0] for one in self.games], axis=-1)
        mine = (count - 1) * tables[a, a] + rest * tables[a, b]
        other = count * tables[b, a] + (rest - 1) * tables[b, b]
        better = self.selection * (mine - other) / (self.size - 1)
        if self.rule == "moran":
            with np.errstate(divide="ignore"):
                better = better + np.log(count) - np.log(rest)
            parent, no = _logistic(better), _logistic(-better)
            up = rest / self.size * (parent * (1 - mutation) + no * mutation)
            down = count / self.size * (no * (1 - mutation) + parent * mutation)
            return up, down
        meet = (1 - mutation) * count * rest / self.size**2
        up = meet * _logistic(better) + mutation * rest / self.size
        down = meet * _logistic(-better) + mutation * count / self.size
        return up, down

    def _steps(self, up: Array, down: Array) -> Array:
        """Return the chances of all the jumps between counts and games, for `Walk`.

        The population moves with the present game, and then the game changes.
        """
        many = len(self.games)
        wide = 2 * many - 1
        stay = np.clip(1 - up - down, 0, None)
        steps = np.zeros((self.size + 1, many, 2 * wide + 1))
        for now in range(many):
            for shift, chance in ((-1, down), (0, stay), (1, up)):
                start = wide + shift * many - now
                steps[:, now, start : start + many] += np.outer(chance[:, now], self.switching[now])
        return steps.reshape(-1, 2 * wide + 1)

    def _check_games(self) -> None:
        if not is_connected(self.switching):
            raise ValueError("after a long time, each game has to be able to come back")

    def _index(self, strategy: str | int) -> int:
        if isinstance(strategy, str):
            if strategy not in self.strategies:
                raise ValueError(f"there is no strategy {strategy!r}")
            return self.strategies.index(strategy)
        return range(len(self.strategies))[strategy]


def _logistic(value: Array) -> Array:
    return np.asarray(expit(value))


def _pick(weights: Array, luck: Array) -> Any:
    """Return one column for each row, in proportion to its weight."""
    edges = np.cumsum(weights, axis=1)
    return np.asarray((luck[:, None] * edges[:, -1:] >= edges).sum(axis=1))
