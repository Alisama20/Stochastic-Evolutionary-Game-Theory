"""Games in normal form: who plays, what they can do, and what each one gets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


class Game:
    """A game where all the players choose at the same time.

    Parameters
    ----------
    payoffs
        One table for each player, all with the same shape. ``payoffs[i][a, b, ...]`` is what
        player ``i`` gets when the first player plays ``a``, the second one ``b``, and so on.
    strategies
        Names of the strategies of each player. Without them they are numbers.
    players
        Names of the players.

    Examples
    --------
    Two hunters can go for a stag together, or for a hare alone.

    >>> hunt = Game([[4, 0], [3, 3]], [[4, 3], [0, 3]], strategies=[["stag", "hare"]] * 2)
    >>> print(hunt)
           stag   hare
    stag   4, 4   0, 3
    hare   3, 0   3, 3
    >>> hunt.payoff("stag", "hare")
    array([0., 3.])
    """

    def __init__(
        self,
        *payoffs: ArrayLike,
        strategies: Sequence[Sequence[str]] | None = None,
        players: Sequence[str] | None = None,
    ) -> None:
        if len(payoffs) < 2:
            raise ValueError(
                "give one table for each player, or use Game.symmetric or Game.zero_sum"
            )
        tables = [np.array(one, dtype=float) for one in payoffs]
        self.shape = tables[0].shape
        if any(one.shape != self.shape for one in tables):
            raise ValueError("all the tables need the same shape")
        if len(self.shape) != len(tables):
            raise ValueError(f"{len(tables)} players need tables with {len(tables)} axes")
        if 0 in self.shape:
            raise ValueError("each player needs at least one strategy")
        if not all(np.isfinite(one).all() for one in tables):
            raise ValueError("the payoffs have to be finite numbers")
        self.payoffs = np.stack(tables)
        self.payoffs.setflags(write=False)
        if strategies is None:
            strategies = [[str(one) for one in range(size)] for size in self.shape]
        self.strategies = tuple(tuple(names) for names in strategies)
        if tuple(len(names) for names in self.strategies) != self.shape:
            raise ValueError("each strategy needs one name")
        if any(len(set(names)) != len(names) for names in self.strategies):
            raise ValueError("a player has two strategies with the same name")
        self.players = tuple(players or (str(one + 1) for one in range(len(tables))))
        if len(self.players) != len(tables):
            raise ValueError("each player needs one name")

    @classmethod
    def symmetric(cls, payoffs: ArrayLike, strategies: Sequence[str] | None = None) -> Game:
        """Return the game of two equal players: ``payoffs[a, b]`` is for the one who plays a."""
        table = np.array(payoffs, dtype=float)
        if table.ndim != 2 or table.shape[0] != table.shape[1]:
            raise ValueError("a symmetric game needs a square table")
        return cls(table, table.T, strategies=None if strategies is None else [strategies] * 2)

    @classmethod
    def zero_sum(
        cls,
        payoffs: ArrayLike,
        strategies: Sequence[Sequence[str]] | None = None,
        players: Sequence[str] | None = None,
    ) -> Game:
        """Return the game where the second player loses what the first one wins."""
        table = np.array(payoffs, dtype=float)
        return cls(table, -table, strategies=strategies, players=players)

    @property
    def is_symmetric(self) -> bool:
        """If the two players have the same strategies and payoffs."""
        same = len(self.shape) == 2 and self.shape[0] == self.shape[1]
        return same and bool(np.array_equal(self.payoffs[0], self.payoffs[1].T))

    def mixed(self, *profile: str | int | ArrayLike) -> tuple[Array, ...]:
        """Return the probabilities of a profile: a name, a number or a list for each player."""
        if len(profile) != len(self.shape):
            raise ValueError(f"the game has {len(self.shape)} players")
        found = []
        for names, one in zip(self.strategies, profile, strict=True):
            if isinstance(one, str):
                if one not in names:
                    raise ValueError(f"there is no strategy {one!r}, only {', '.join(names)}")
                one = names.index(one)
            chances = np.array(one, dtype=float)
            if chances.ndim == 0:
                chances = np.eye(len(names))[int(chances)]
            if chances.shape != (len(names),):
                raise ValueError(f"a player has {len(names)} strategies, not {chances.size}")
            if (chances < 0).any() or abs(chances.sum() - 1) > 1e-6:
                raise ValueError("the probabilities have to be positive and add to 1")
            found.append(chances)
        return tuple(found)

    def payoff(self, *profile: str | int | ArrayLike) -> Array:
        """Return what each player gets on average."""
        chances = self.mixed(*profile)
        each = zip(chances, self.options(*chances), strict=True)
        return np.array([one @ options for one, options in each])

    def options(self, *profile: str | int | ArrayLike) -> tuple[Array, ...]:
        """Return what each player would get with each strategy, if the others do not change."""
        chances = self.mixed(*profile)
        return tuple(_against(table, chances, (i,)) for i, table in enumerate(self.payoffs))

    def regret(self, *profile: str | int | ArrayLike) -> float:
        """Return the most that a player can win by changing alone. In an equilibrium it is 0."""
        chances = self.mixed(*profile)
        each = zip(chances, self.options(*chances), strict=True)
        return max(0.0, *(float(options.max() - one @ options) for one, options in each))

    def restrict(self, *keep: Sequence[int]) -> Game:
        """Return the game with only some of the strategies of each player."""
        return Game(
            *(table[np.ix_(*keep)] for table in self.payoffs),
            strategies=[
                [names[k] for k in one] for names, one in zip(self.strategies, keep, strict=True)
            ],
            players=self.players,
        )

    def __repr__(self) -> str:
        sizes = " x ".join(map(str, self.shape))
        return f"<Game of {len(self.shape)} players with {sizes} strategies>"

    def __str__(self) -> str:
        if len(self.shape) != 2:
            return repr(self)
        cells = [
            [", ".join(f"{one:.4g}" for one in self.payoffs[:, a, b]) for b in range(self.shape[1])]
            for a in range(self.shape[0])
        ]
        rows = [["", *self.strategies[1]]]
        rows += [[name, *row] for name, row in zip(self.strategies[0], cells, strict=True)]
        wide = [max(map(len, column)) for column in zip(*rows, strict=True)]
        lines = ("   ".join(f"{c:<{w}}" for c, w in zip(row, wide, strict=True)) for row in rows)
        return "\n".join(line.rstrip() for line in lines)


@dataclass(frozen=True)
class Profile:
    """What each player does, and what they get."""

    game: Game
    strategies: tuple[Array, ...]
    """Probability of each strategy, for each player."""

    @property
    def payoffs(self) -> Array:
        """What each player gets on average."""
        return self.game.payoff(*self.strategies)

    @property
    def regret(self) -> float:
        """The most that a player can win by changing alone. In an equilibrium it is 0."""
        return self.game.regret(*self.strategies)

    def __getitem__(self, player: int) -> Array:
        return self.strategies[player]

    def __str__(self) -> str:
        lines = []
        each = zip(
            self.game.players, self.game.strategies, self.strategies, self.payoffs, strict=True
        )
        for player, names, chances, payoff in each:
            # A zero with some rounding is a zero.
            payoff = payoff if abs(payoff) > 1e-12 * np.abs(self.game.payoffs).max() else 0.0
            pairs = zip(names, chances, strict=True)
            plays = ", ".join(f"{name} {one:.4g}" for name, one in pairs if one > 1e-9)
            lines.append(f"player {player}: {plays} (gets {payoff:.4g})")
        return "\n".join(lines)


def _against(table: Any, chances: Sequence[Array], free: tuple[int, ...]) -> Array:
    """Return the average of a table over all the players that are not free."""
    for player in reversed(range(len(chances))):
        if player not in free:
            table = np.tensordot(table, chances[player], axes=(player, 0))
    return np.asarray(table)
