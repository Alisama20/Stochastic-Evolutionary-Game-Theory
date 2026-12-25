"""Groups that work together, and how to share what they win or what they pay."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import count
from math import comb
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linprog

from .game import Array


class Coalitions:
    """What each group of players can win if they work together.

    Parameters
    ----------
    players
        The names, up to 20.
    value
        What a group wins: a function of a ``frozenset`` of names. Nobody wins 0.

    Examples
    --------
    Three people come home from the same party. A taxi alone costs 6, 12 and 42 euros, and it can
    take all of them for 42. How much does each one pay?

    >>> costs = {"Ana": 6, "Leo": 12, "Eva": 42}
    >>> taxi = Coalitions(costs, lambda group: -max(costs[who] for who in group))
    >>> taxi.shapley()
    {'Ana': -2.0, 'Leo': -5.0, 'Eva': -35.0}
    """

    def __init__(
        self,
        players: Sequence[str] | Mapping[str, object],
        value: Callable[[frozenset[str]], float],
    ) -> None:
        self.players = tuple(players)
        many = len(self.players)
        if not 1 <= many <= 20:
            raise ValueError("there can be from 1 to 20 players, see voting_power for more")
        if len(set(self.players)) < many:
            raise ValueError("two players have the same name")
        self.values = np.zeros(1 << many)
        for number in range(1, 1 << many):
            self.values[number] = value(self._group(number))
        if not np.isfinite(self.values).all():
            raise ValueError("what a group wins has to be a finite number")

    def _group(self, number: int) -> frozenset[str]:
        return frozenset(who for k, who in enumerate(self.players) if number >> k & 1)

    def _named(self, shares: Array) -> dict[str, float]:
        return {
            who: round(float(one), 12) + 0.0 for who, one in zip(self.players, shares, strict=True)
        }

    def _extra(self) -> tuple[Array, Array]:
        """Return what each player adds to each group without them, and the sizes."""
        many = len(self.players)
        numbers = np.arange(1 << many)
        without = np.array([numbers[numbers >> k & 1 == 0] for k in range(many)])
        extra = [self.values[one | 1 << k] - self.values[one] for k, one in enumerate(without)]
        return np.array(extra), _who(without.ravel(), many).sum(axis=1).reshape(without.shape)

    def shapley(self) -> dict[str, float]:
        """Share what all win together: each one gets what they add, on average.

        The players arrive one by one in all the possible orders, and each one gets what the group
        wins when they arrive.
        """
        many = len(self.players)
        extra, sizes = self._extra()
        weight = np.array([1 / (many * comb(many - 1, size)) for size in range(many)])
        return self._named((extra * weight[sizes.astype(int)]).sum(axis=1))

    def banzhaf(self) -> dict[str, float]:
        """Return what each player adds on average to a group, if all the groups are as likely.

        In a vote it is the probability that one vote changes the result. They do not add to what
        all win together.
        """
        return self._named(self._extra()[0].mean(axis=1))

    def nucleolus(self) -> dict[str, float]:
        """Share what all win together so that the group that complains most complains least.

        The complaint of a group is what it wins alone minus what it gets. After the largest
        complaint, it makes the second one as small as possible, and so on. If there is any way to
        share where no group wants to leave, this is one of them.
        """
        many = len(self.players)
        if many == 1:
            return self._named(self.values[1:])
        whole = (1 << many) - 1
        size = float(np.abs(self.values).max()) or 1.0
        values = self.values / size
        fixed = [whole]
        limits = [values[whole]]
        numbers = np.arange(1, whole)
        free = np.ones(len(numbers), dtype=bool)
        active = np.array([1 << k for k in range(many)] + [whole ^ 1 << k for k in range(many)])
        shares = np.zeros(many)
        while np.linalg.matrix_rank(_who(np.array(fixed), many)) < many:
            active = active[free[active - 1]]
            if not len(active):
                active = numbers[free][:1]
            for turn in count():
                # Only some groups are in the program, and the ones that complain more come in.
                found = linprog(
                    np.append(np.zeros(many), 1.0),
                    A_ub=np.hstack([-_who(active, many), -np.ones((len(active), 1))]),
                    b_ub=-values[active],
                    A_eq=np.hstack([_who(np.array(fixed), many), np.zeros((len(fixed), 1))]),
                    b_eq=np.array(limits),
                    bounds=[(None, None)] * many + [(-10 * many, None)],
                )
                if found.x is None:
                    raise RuntimeError("the shares were not found")
                shares, largest = found.x[:-1], found.x[-1]
                complaint = np.where(free, values[1:whole] - self._sums(shares)[1:whole], -np.inf)
                worst = np.argsort(-complaint)[: many << turn]
                worst = numbers[worst[complaint[worst] > largest + 1e-9]]
                new = np.setdiff1d(worst, active)
                if not len(new):
                    break
                active = np.append(active, new)
            # The groups that cannot complain less, whatever the others do.
            tight = active[-found.ineqlin.marginals > 1e-9]
            for one in tight:
                more = [*fixed, int(one)]
                if np.linalg.matrix_rank(_who(np.array(more), many)) == len(more):
                    fixed.append(int(one))
                    limits.append(values[one] - largest)
            # What the fixed groups say about the others.
            basis = np.linalg.qr(_who(np.array(fixed), many).T)[0]
            rows = _who(numbers, many)
            free &= np.abs(rows - rows @ basis @ basis.T).max(axis=1) > 1e-9
        shares = np.linalg.lstsq(_who(np.array(fixed), many), np.array(limits), rcond=None)[0]
        return self._named(shares * size)

    def _sums(self, shares: ArrayLike) -> Array:
        """Return what each group gets."""
        sums = np.zeros(1)
        for one in np.array(shares, dtype=float):
            sums = np.concatenate([sums, sums + one])
        return sums

    def complaint(self, shares: Mapping[str, float]) -> tuple[frozenset[str], float]:
        """Return the group that loses most with these shares, and how much more it wins alone.

        If the number is not positive, no group wants to leave: the shares are in the core.
        """
        if set(shares) != set(self.players):
            raise ValueError("each player needs a share")
        if len(self.players) == 1:
            return self._group(1), float(self.values[1] - shares[self.players[0]])
        extra = self.values - self._sums([shares[who] for who in self.players])
        worst = int(np.argmax(extra[1:-1])) + 1
        return self._group(worst), round(float(extra[worst]), 12) + 0.0

    def __repr__(self) -> str:
        return f"<Coalitions of {len(self.players)} players>"


def _who(numbers: NDArray[Any], many: int) -> Array:
    """Return a table of 0 and 1 that says who is in each group."""
    return np.asarray(numbers[:, None] >> np.arange(many) & 1, dtype=float)


def voting_power(votes: Mapping[str, int], needed: int) -> dict[str, float]:
    """Return the power of each member of a vote, from 0 to 1.

    The members arrive one by one in all the possible orders, and one of them makes the group win.
    The power is how often it is each one: the value of Shapley. It is exact, also with hundreds of
    members.

    Parameters
    ----------
    votes
        How many votes has each member.
    needed
        How many votes are needed to win.

    Examples
    --------
    In 1958 the ministers of the first six countries of the European Economic Community needed 12
    votes of 17. Luxembourg had one vote, but it never changed anything:

    >>> votes = {"Germany": 4, "France": 4, "Italy": 4, "Belgium": 2, "Netherlands": 2,
    ...          "Luxembourg": 1}
    >>> for country, power in voting_power(votes, needed=12).items():
    ...     print(f"{country} {power:.3f}")
    Germany 0.233
    France 0.233
    Italy 0.233
    Belgium 0.150
    Netherlands 0.150
    Luxembourg 0.000
    """
    each = list(votes.values())
    if any(one != int(one) or one < 0 for one in each):
        raise ValueError("the votes have to be whole numbers, and not negative")
    if not 0 < needed <= sum(each):
        raise ValueError("needed has to be between 1 and all the votes")
    whole = sum(each)
    # If each member comes in before the time t, that goes from 0 to 1, the order is random. The
    # result is a polynomial in t, so the integral of Gauss is exact.
    points, weights = np.polynomial.legendre.leggauss(len(each) // 2 + 1)
    time = (points + 1) / 2
    chances = np.zeros((whole + 1, len(time)))
    chances[0] = 1.0
    for one in each:
        after = chances * (1 - time)
        after[one:] += time * chances[: whole + 1 - one]
        chances = after
    half = len(time) // 2
    power = {0: 0.0}
    for size in set(each) - {0}:
        # The votes of the others: take one member away, from the side that keeps the digits.
        early = _without(chances[:, :half], time[:half], size)[: whole - size + 1]
        late = _without(chances[::-1, half:], 1 - time[half:], size)[whole - size :: -1]
        others = np.hstack([early, late])
        changes = others[max(needed - size, 0) : needed].sum(axis=0)
        power[size] = float(weights @ changes / 2)
    return {who: power[size] for who, size in votes.items()}


def _without(chances: Array, time: Array, size: int) -> Array:
    """Return the chances of each number of votes without one member."""
    found = chances / (1 - time)
    ratio = time / (1 - time)
    for start in range(size, len(chances), size):
        block = found[start : start + size]
        block -= ratio * found[start - size : start][: len(block)]
    return found
