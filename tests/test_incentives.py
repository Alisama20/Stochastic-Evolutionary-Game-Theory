import numpy as np
import pytest

from gametheorykit import Game, People, incentives

HUNT = Game.symmetric([[40, 0], [30, 30]], ["stag", "hare"])


def test_an_insurance_is_the_cheapest():
    # Who goes alone for the stag gets as much as with a hare, and nobody pays if both go.
    found = incentives(HUNT, ["stag", "stag"], chance=0.8)
    np.testing.assert_allclose(found.payments[0], [[0, 30], [0, 0]], atol=0.01)
    np.testing.assert_allclose(found.payments[1], [[0, 0], [30, 0]], atol=0.01)
    assert People().play(HUNT)[0][0] < 0.3
    assert found.profile[0][0] > 0.8
    one = found.profile[0]
    assert found.cost == pytest.approx(2 * 30 * one[0] * one[1], rel=1e-3)
    assert found.profile.game.payoff("stag", "hare")[0] == pytest.approx(30, abs=0.01)


def test_nothing_is_cheaper():
    rng = np.random.default_rng(5)
    for _ in range(4):
        game = Game(*rng.integers(1, 51, (2, 2, 2)).astype(float))
        found = incentives(game, [0, 1], chance=0.7)
        assert min(found.profile[0][0], found.profile[1][1]) > 0.7 - 1e-9
        tables = np.zeros((20000, 2, 2, 2))
        tables[:, 0, 0] = rng.exponential(size=(20000, 2)) * rng.uniform(0, 60, (20000, 1))
        tables[:, 1, :, 1] = rng.exponential(size=(20000, 2)) * rng.uniform(0, 60, (20000, 1))
        tables = np.minimum(tables, 2 * np.ptp(game.payoffs))
        first, second = People()._play(game.payoffs + tables)
        cost = np.einsum("giab,ga,gb->g", tables, first, second)
        enough = (first[:, 0] >= 0.7) & (second[:, 1] >= 0.7)
        assert found.cost <= cost[enough].min() * (1 + 1e-6)


def test_goals():
    # They already do it.
    free = incentives(HUNT, ["hare", None], chance=0.6)
    assert free.cost == 0
    assert not np.any(free.payments)
    one = incentives(HUNT, ["stag", None], chance=0.6)
    assert not one.payments[1].any()
    assert one.payments[0][0].any()
    assert not one.payments[0][1].any()
    three = Game(*np.random.default_rng(2).integers(1, 51, (3, 2, 2, 2)).astype(float))
    found = incentives(three, [0, 1, 0], chance=0.6)
    assert min(found.profile[0][0], found.profile[1][1], found.profile[2][0]) > 0.6 - 1e-9


def test_wrong_goals():
    for goal, others in (
        (["stag"], {}),
        ([None, None], {}),
        ([0, 0], {"chance": 1}),
        ([0, 0], {"limit": 0}),
    ):
        with pytest.raises(ValueError, match=r"players|goal|chance|limit"):
            incentives(HUNT, goal, **others)
    with pytest.raises(ValueError, match="larger limit"):
        incentives(HUNT, ["stag", "stag"], chance=0.95, limit=1)
