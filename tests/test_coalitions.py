"""Groups that share."""

from __future__ import annotations

from functools import partial
from itertools import permutations

import numpy as np
import pytest
from scipy.optimize import linprog

from gametheorykit import Coalitions, voting_power


def random_groups(seed: int, many: int, *, whole: bool) -> tuple[Coalitions, np.ndarray]:
    random = np.random.default_rng(seed)
    values = random.integers(0, 9, 1 << many) if whole else random.normal(size=1 << many)
    values = np.append(0, values[1:]).astype(float)
    names = [str(k) for k in range(many)]
    return Coalitions(names, lambda group: values[sum(1 << int(one) for one in group)]), values


@pytest.mark.parametrize("whole", [True, False])
def test_shapley_is_the_mean_of_all_the_orders(whole: bool) -> None:
    game, values = random_groups(1, 5, whole=whole)
    each = np.zeros(5)
    orders = list(permutations(range(5)))
    for order in orders:
        group = 0
        for one in order:
            each[one] += values[group | 1 << one] - values[group]
            group |= 1 << one
    assert list(game.shapley().values()) == pytest.approx(each / len(orders))


def is_nucleolus(values: np.ndarray, shares: np.ndarray) -> bool:
    """Kohlberg (1971): the groups with a complaint or a larger one have to be balanced."""
    many = len(shares)
    groups = np.arange(1, len(values) - 1)
    who = (groups[:, None] >> np.arange(many) & 1).astype(float)
    complaints = values[groups] - who @ shares
    for level in np.unique(complaints.round(7))[::-1]:
        rows = who[complaints > level - 1e-6]
        found = linprog(
            np.append(np.zeros(len(rows)), -1),
            A_ub=np.hstack([-np.eye(len(rows)), np.ones((len(rows), 1))]),
            b_ub=np.zeros(len(rows)),
            A_eq=np.hstack([rows.T, np.zeros((many, 1))]),
            b_eq=np.ones(many),
            bounds=[(0, None)] * len(rows) + [(None, 1)],
        )
        if found.x is None or -found.fun < 1e-9:
            return False
        if np.linalg.matrix_rank(rows) == many:
            break
    return True


@pytest.mark.parametrize("seed", range(12))
def test_the_nucleolus(seed: int) -> None:
    game, values = random_groups(seed, 3 + seed % 4, whole=seed % 2 == 0)
    shares = np.array(list(game.nucleolus().values()))
    assert shares.sum() == pytest.approx(values[-1], abs=1e-9)
    assert is_nucleolus(values, shares)
    assert not is_nucleolus(values, shares + 0.01 * np.eye(len(shares))[0] - 0.01 / len(shares))


@pytest.mark.parametrize(
    ("money", "shares"),
    [(100, [100 / 3] * 3), (200, [50, 75, 75]), (300, [50, 100, 150])],
)
def test_the_talmud(money: float, shares: list[float]) -> None:
    """A man owes 100, 200 and 300, and does not have so much (Ketubot 93a)."""
    debts = {"first": 100, "second": 200, "third": 300}
    game = Coalitions(
        debts, lambda group: max(0, money - sum(debts[one] for one in debts if one not in group))
    )
    assert list(game.nucleolus().values()) == pytest.approx(shares)
    assert game.complaint(game.nucleolus())[1] <= 0


def test_who_wants_to_leave() -> None:
    glove = Coalitions(
        ["left", "right", "other"], lambda one: float("left" in one and len(one) > 1)
    )
    group, amount = glove.complaint(glove.shapley())
    assert amount == pytest.approx(1 / 6)
    assert "left" in group
    assert glove.nucleolus() == pytest.approx({"left": 1, "right": 0, "other": 0})
    assert glove.complaint(glove.nucleolus())[1] == pytest.approx(0)
    assert glove.banzhaf() == pytest.approx({"left": 0.75, "right": 0.25, "other": 0.25})
    alone = Coalitions(["Ana"], lambda _: 3.0)
    assert alone.nucleolus() == alone.shapley() == {"Ana": 3.0}
    assert alone.complaint({"Ana": 3.0})[1] == 0


def enough(votes: dict[str, int], needed: int, group: frozenset[str]) -> float:
    return float(sum(votes[one] for one in group) >= needed)


def test_votes() -> None:
    random = np.random.default_rng(3)
    for many in (1, 2, 5, 8):
        votes = {str(k): int(one) for k, one in enumerate(random.integers(1, 7, many))}
        votes["nothing"] = 0
        needed = int(random.integers(1, sum(votes.values()) + 1))
        wins = Coalitions(votes, partial(enough, votes, needed))
        assert voting_power(votes, needed) == pytest.approx(wins.shapley(), abs=1e-12)
    many_votes = {str(k): 1 + k % 9 for k in range(120)}
    assert sum(voting_power(many_votes, 400).values()) == pytest.approx(1)


def test_what_is_not_possible() -> None:
    with pytest.raises(ValueError, match="from 1 to 20"):
        Coalitions([], lambda _: 0)
    with pytest.raises(ValueError, match="same name"):
        Coalitions(["a", "a"], lambda _: 0)
    with pytest.raises(ValueError, match="finite"):
        Coalitions(["a"], lambda _: np.inf)
    with pytest.raises(ValueError, match="needs a share"):
        Coalitions(["a", "b"], len).complaint({"a": 1})
    with pytest.raises(ValueError, match="whole numbers"):
        voting_power({"a": -1, "b": 3}, 1)
    with pytest.raises(ValueError, match="between 1"):
        voting_power({"a": 1}, 2)
