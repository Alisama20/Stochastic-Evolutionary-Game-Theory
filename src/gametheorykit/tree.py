"""Games in turns, where a player may not see all that has happened."""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import product
from math import prod
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog
from scipy.sparse import coo_array, csr_array, hstack

from .game import Array, Game


@dataclass(frozen=True)
class Turn:
    """A player has to choose.

    Parameters
    ----------
    player
        Who chooses.
    moves
        What comes after each move: another `Turn`, a `Luck`, or what each player gets.
    sees
        What the player knows. If two turns of a player have the same one, the player cannot
        distinguish them. Without it, the player knows all that has happened.
    """

    player: str
    moves: Mapping[str, Node]
    sees: Hashable = None


@dataclass(frozen=True)
class Luck:
    """Nobody chooses: each thing happens with a probability."""

    moves: Mapping[str, tuple[float, Node]]


Node: TypeAlias = "Turn | Luck | Sequence[float]"


@dataclass(frozen=True)
class _Place:
    """All the turns that a player cannot distinguish."""

    player: int
    sees: Hashable
    moves: tuple[str, ...]
    before: int
    """The last move of the same player, or -1."""
    turns: int
    """How many turns are in this place."""


class Tree:
    """A game where the players move in turns.

    Use it as any other game: `equilibrium` and `quantal_response` work with it. `game` writes it
    as a table, for all the rest.

    Parameters
    ----------
    first
        The first `Turn` or `Luck`. Everything else is inside.
    players
        The names in the order of the payoffs. Without them, in the order of their first turn.

    Examples
    --------
    Ana has 10 euros and offers Leo a half or only 2. If Leo says no, both get nothing. Leo can
    say that he will reject the 2 euros, but it is an empty threat:

    >>> from gametheorykit import equilibrium
    >>> game = Tree(
    ...     Turn("Ana", {
    ...         "5 euros": Turn("Leo", {"yes": (5, 5), "no": (0, 0)}),
    ...         "2 euros": Turn("Leo", {"yes": (8, 2), "no": (0, 0)}),
    ...     })
    ... )
    >>> print(equilibrium(game))
    Ana: 2 euros 1
    Leo, after 5 euros: yes 1
    Leo, after 2 euros: yes 1
    Ana gets 8, Leo gets 2
    """

    def __init__(self, first: Turn | Luck, players: Sequence[str] | None = None) -> None:
        self.first = first
        names: list[str] = list(players or ())
        fixed = bool(names)
        places: dict[tuple[int, Hashable], int] = {}
        known: list[_Place] = []
        starts: list[int] = []
        many = 0
        ends: list[tuple[float, tuple[int, ...], tuple[float, ...]]] = []
        #: node, probability of the luck, all the moves, last move of each player, story
        todo: list[tuple[Any, float, tuple[int, ...], dict[int, int], tuple[str, ...]]] = [
            (first, 1.0, (), {}, ())
        ]
        while todo:
            node, chance, path, last, story = todo.pop()
            if isinstance(node, Luck):
                parts = [float(one) for one, _ in node.moves.values()]
                if not parts or min(parts) < 0 or abs(sum(parts) - 1) > 1e-9:
                    raise ValueError("the probabilities of the luck have to add to 1")
                for name, (one, after) in reversed(list(node.moves.items())):
                    if one > 0:
                        todo.append((after, chance * one, path, last, (*story, name)))
            elif isinstance(node, Turn):
                if node.player not in names:
                    if fixed:
                        raise ValueError(f"{node.player!r} is not one of the players")
                    names.append(node.player)
                who, moves = names.index(node.player), tuple(node.moves)
                if not moves:
                    raise ValueError(f"{node.player} has a turn without moves")
                sees = _Story(story) if node.sees is None else node.sees
                before = last.get(who, -1)
                at = places.get((who, sees))
                if at is None:
                    at = places[who, sees] = len(known)
                    known.append(_Place(who, sees, moves, before, 1))
                    starts.append(many)
                    many += len(moves)
                else:
                    old = known[at]
                    if old.moves != moves:
                        raise ValueError(
                            f"{node.player} sees {sees!r} in two turns with different moves"
                        )
                    if old.before != before:
                        raise ValueError(
                            f"{node.player} sees {sees!r} in two turns, but did something "
                            "different before: the players do not forget what they did"
                        )
                    known[at] = _Place(who, sees, moves, before, old.turns + 1)
                for k, name in reversed(list(enumerate(moves))):
                    move = starts[at] + k
                    todo.append(
                        (node.moves[name], chance, (*path, move), {**last, who: move},
                         (*story, name))
                    )  # fmt: skip
            else:
                ends.append((chance, path, tuple(float(one) for one in node)))
        self.players = tuple(names)
        if any(len(one) != len(names) for _, _, one in ends):
            raise ValueError(f"each end needs the payoffs of the {len(names)} players")
        self.places = tuple(known)
        self.starts = np.array(starts, dtype=int)
        self.moves = many
        self.luck = np.array([one for one, _, _ in ends])
        self.payoffs = np.array([one for _, _, one in ends])
        if not np.isfinite(self.payoffs).all():
            raise ValueError("the payoffs have to be finite numbers")
        rows = [k for k, (_, path, _) in enumerate(ends) for _ in path]
        columns = [move for _, path, _ in ends for move in path]
        self.uses = csr_array(
            (np.ones(len(rows)), (rows, columns)), shape=(len(ends), many), dtype=float
        )
        self.owner = np.repeat(
            np.array([one.player for one in known], dtype=int), [len(one.moves) for one in known]
        )

    @property
    def sees_all(self) -> bool:
        """If the players always know all that has happened, as in chess."""
        return all(one.turns == 1 for one in self.places)

    def game(self, limit: int = 5_000_000) -> Game:
        """Return the same game as a table: each strategy says what to do in every turn.

        The table grows very fast. With more than ``limit`` numbers there is an error.
        """
        plans = [list(self._plans(who)) for who in range(len(self.players))]
        if prod(map(len, plans)) * len(plans) > limit:
            raise ValueError("the table is too large, use equilibrium or quantal_response")
        table = self.payoffs.T * self.luck
        for who, mine in enumerate(plans):
            # Which ends are possible with each plan.
            possible = np.ones((len(mine), len(self.luck)))
            own = self.uses[:, np.flatnonzero(self.owner == who)].tocsc()
            for row, plan in enumerate(mine):
                kept = np.isin(np.flatnonzero(self.owner == who), list(plan))
                possible[row] = own @ (~kept).astype(float) == 0
            table = table[..., None, :] * possible
        tables = table.sum(axis=-1)
        names = [[", ".join(map(self._name, plan)) or "-" for plan in mine] for mine in plans]
        for who, each in enumerate(names):
            if len(set(each)) < len(each):
                names[who] = [f"{one} ({k})" for k, one in enumerate(each)]
        return Game(*tables, strategies=names, players=self.players)

    def _plans(self, who: int) -> Iterator[tuple[int, ...]]:
        """Return all the plans of a player, without the turns that the same plan avoids."""

        def after(move: int) -> list[tuple[int, ...]]:
            each = []
            for at, place in enumerate(self.places):
                if place.player == who and place.before == move:
                    options = range(self.starts[at], self.starts[at] + len(place.moves))
                    each.append([(k, *rest) for k in options for rest in after(k)])
            return [tuple(k for part in one for k in part) for one in product(*each)]

        yield from after(-1)

    def _name(self, move: int) -> str:
        at = int(np.searchsorted(self.starts, move, side="right")) - 1
        return self.places[at].moves[move - int(self.starts[at])]

    def __repr__(self) -> str:
        return (
            f"<Tree of {len(self.players)} players with {len(self.places)} places to choose "
            f"and {len(self.luck)} ends>"
        )


class _Story(tuple[str, ...]):
    """All that has happened before a turn."""

    __slots__ = ()

    def __repr__(self) -> str:
        return ", ".join(self) or "the start"


@dataclass(frozen=True)
class Plan:
    """What each player does in each turn."""

    tree: Tree
    chances: Array
    """Probability of each move, one place after another."""

    @cached_property
    def payoffs(self) -> Array:
        """What each player gets on average."""
        found: Array = self.reached @ self.tree.payoffs
        return found

    @cached_property
    def reached(self) -> Array:
        """Probability of each end."""
        found: Array = self.tree.luck * _products(self.tree, self.chances)
        return found

    @cached_property
    def regret(self) -> float:
        """The most that a player can win by changing alone. In an equilibrium it is 0."""
        best = [_best_answer(self.tree, self.chances, who) for who in range(len(self.payoffs))]
        return max(0.0, *(float(one - now) for one, now in zip(best, self.payoffs, strict=True)))

    def __getitem__(self, place: tuple[str, Hashable] | str) -> dict[str, float]:
        """Return the moves of a player: ``plan["Leo", "2 euros"]``.

        The second part is what the player sees, or the moves until there.
        """
        player, sees = (place, None) if isinstance(place, str) else place
        for at, one in enumerate(self.tree.places):
            if self.tree.players[one.player] == player and _same(one.sees, sees):
                start = self.tree.starts[at]
                part = self.chances[start : start + len(one.moves)]
                return dict(zip(one.moves, map(float, part), strict=True))
        raise KeyError(place)

    def __str__(self) -> str:
        lines = []
        for one, start in zip(self.tree.places, self.tree.starts, strict=True):
            part = self.chances[start : start + len(one.moves)]
            each = zip(one.moves, part, strict=True)
            plays = ", ".join(f"{name} {chance:.4g}" for name, chance in each if chance > 1e-9)
            who = self.tree.players[one.player]
            if not isinstance(one.sees, _Story):
                who = f"{who}, sees {one.sees}"
            elif one.sees:
                who = f"{who}, after {one.sees!r}"
            lines.append(f"{who}: {plays}")
        size = np.abs(self.tree.payoffs).max()
        each = zip(self.tree.players, self.payoffs, strict=True)
        gets = [f"{who} gets {0 if abs(one) < 1e-12 * size else one:.4g}" for who, one in each]
        return "\n".join([*lines, ", ".join(gets)])


def _same(sees: Hashable, asked: Hashable) -> bool:
    if isinstance(sees, _Story):
        if asked is None or isinstance(asked, str):
            asked = () if asked is None else (asked,)
        return isinstance(asked, tuple) and tuple(sees) == asked
    return sees == asked


def _products(tree: Tree, chances: Array, of: int | None = None) -> Array:
    """Return the probability of the moves of each end, of all the players except one."""
    with np.errstate(divide="ignore"):
        logs = np.maximum(np.log(chances), -1e6)
    if of is not None:
        logs = np.where(tree.owner == of, 0.0, logs)
    return np.asarray(np.exp(tree.uses @ logs))


def _best_answer(tree: Tree, chances: Array, who: int) -> float:
    """Return the most that a player can get if the others do not change."""
    gets = tree.luck * _products(tree, chances, who) * tree.payoffs[:, who]
    mine = np.flatnonzero(tree.owner == who)
    # The last move of the player before each end. With perfect memory it has all of them.
    last = _last(tree, who)
    values = np.zeros(tree.moves + 1)
    np.add.at(values, last, gets)
    for at in reversed(range(len(tree.places))) if len(mine) else ():
        place = tree.places[at]
        if place.player == who:
            start = tree.starts[at]
            values[place.before] += values[start : start + len(place.moves)].max()
    return float(values[-1])


def _last(tree: Tree, who: int) -> NDArray[np.int_]:
    """Return the last move of a player before each end, or -1."""
    uses = tree.uses.tocoo()
    found = np.full(len(tree.luck), -1)
    keep = tree.owner[uses.col] == who
    np.maximum.at(found, uses.row[keep], uses.col[keep])
    return found


def backward(tree: Tree) -> Plan:
    """Solve a game where the players see everything, from the end to the beginning."""
    chances = np.zeros(tree.moves)
    values: list[tuple[float, ...]] = []
    count = iter(range(len(tree.places)))
    todo: list[tuple[Any, int]] = [(tree.first, -1)]
    # First all the turns in the same order as in the tree, and then their values.
    order: list[tuple[Any, int, list[int]]] = []
    while todo:
        node, up = todo.pop()
        me = len(order)
        at = next(count) if isinstance(node, Turn) else -1
        order.append((node, at, []))
        if up >= 0:
            order[up][2].append(me)
        if isinstance(node, Turn):
            todo += [(after, me) for after in reversed(list(node.moves.values()))]
        elif isinstance(node, Luck):
            todo += [
                (after, me) for chance, after in reversed(list(node.moves.values())) if chance > 0
            ]
    values = [()] * len(order)
    for me in reversed(range(len(order))):
        node, at, after = order[me]
        if isinstance(node, Turn):
            who = tree.places[at].player
            best = int(np.argmax([values[one][who] for one in after]))
            chances[tree.starts[at] + best] = 1
            values[me] = values[after[best]]
        elif isinstance(node, Luck):
            parts = [chance for chance, _ in node.moves.values() if chance > 0]
            each = [np.multiply(c, values[one]) for c, one in zip(parts, after, strict=True)]
            values[me] = tuple(map(float, np.sum(each, axis=0)))
        else:
            values[me] = tuple(map(float, node))
    return Plan(tree, chances)


def safest(tree: Tree) -> Plan:
    """Solve a game of two players where one wins what the other loses, as poker.

    The linear program has one number for each move, and not for each plan.
    """
    chances = np.zeros(tree.moves)
    lasts = [_last(tree, who) for who in (0, 1)]
    for who in (0, 1):
        # x[k] is the probability of the moves of this player until k. The other one answers with
        # the worst for them, and v is the value of each place of the other one.
        mine, theirs = lasts[who], lasts[1 - who]
        gains = tree.luck * (tree.payoffs[:, who] - tree.payoffs[:, who].mean())
        table = coo_array((gains, (theirs + 1, mine + 1)), shape=(tree.moves + 1,) * 2).tocsr()
        places = [[at for at, one in enumerate(tree.places) if one.player == k] for k in (0, 1)]
        limits, equal = [], []  # (row, column, number)
        for column, at in enumerate(places[1 - who], start=1):
            place, start = tree.places[at], tree.starts[at]
            limits += [(start + k + 1, column, 1.0) for k in range(len(place.moves))]
            limits.append((place.before + 1, column, -1.0))
        limits.append((0, 0, 1.0))
        rows = np.append(0, np.flatnonzero(tree.owner == 1 - who) + 1)
        for row, at in enumerate(places[who], start=1):
            place, start = tree.places[at], tree.starts[at]
            equal += [(row, start + k + 1, 1.0) for k in range(len(place.moves))]
            equal.append((row, place.before + 1, -1.0))
        equal.append((0, 0, 1.0))
        values = len(places[1 - who]) + 1
        r, c, x = map(np.array, zip(*limits, strict=True))
        worst = coo_array((x, (r, c)), shape=(tree.moves + 1, values)).tocsr()[rows]
        r, c, x = map(np.array, zip(*equal, strict=True))
        flow = coo_array((x, (r, c)), shape=(len(places[who]) + 1, tree.moves + 1)).tocsr()
        columns = np.append(0, np.flatnonzero(tree.owner == who) + 1)
        found = linprog(
            np.append(np.zeros(len(columns)), np.append(-1.0, np.zeros(values - 1))),
            A_ub=hstack([-table[rows][:, columns], worst]),
            b_ub=np.zeros(len(rows)),
            A_eq=hstack([flow[:, columns], csr_array((flow.shape[0], values))]),
            b_eq=np.append(1.0, np.zeros(flow.shape[0] - 1)),
            bounds=[(0, None)] * len(columns) + [(None, None)] * values,
        )
        if found.x is None:
            raise RuntimeError("no equilibrium was found")
        whole = np.zeros(tree.moves + 1)
        whole[columns] = np.clip(found.x[: len(columns)], 0, None)
        for at in places[who]:
            start, size = tree.starts[at], len(tree.places[at].moves)
            part = whole[start + 1 : start + size + 1]
            total = part.sum()
            chances[start : start + size] = part / total if total > 1e-12 else 1 / size
    return Plan(tree, chances)


def gains(tree: Tree, logs: Array) -> tuple[Array, Array]:
    """Return what each move gives when it is reached, and its slope with the logarithms.

    It uses logarithms because some turns are almost never reached, and what a player thinks there
    depends on the quotient of two very small numbers.
    """
    uses, many = tree.uses, tree.moves
    dense = uses.toarray()
    ways = np.log(tree.luck) + uses @ logs
    each = np.where(dense > 0, ways[:, None], -np.inf)
    each = np.exp(each - each.max(axis=0))
    each /= each.sum(axis=0)
    payoffs = tree.payoffs[:, tree.owner]
    found = (each * payoffs).sum(axis=0)
    slope = (each * (payoffs - found)).T @ dense
    slope[np.arange(many), np.arange(many)] = 0
    return found, slope
