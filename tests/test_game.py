import numpy as np
import pytest

from gametheorykit import Game, Profile, classic


def test_payoffs_of_a_mixed_profile():
    game = Game([[1, 2], [3, 4]], [[5, 6], [7, 8]])
    np.testing.assert_allclose(game.payoff([0.5, 0.5], [0.25, 0.75]), [2.75, 6.75])
    np.testing.assert_allclose(game.payoff(1, "0"), [3, 7])


def test_three_players():
    tables = np.arange(24.0).reshape(3, 2, 2, 2)
    game = Game(*tables)
    chances = [0.2, 0.8], [0.5, 0.5], [0.9, 0.1]
    exact = np.einsum("pabc,a,b,c->p", tables, *chances)
    np.testing.assert_allclose(game.payoff(*chances), exact)
    second = np.einsum("abc,a,c->b", tables[1], chances[0], chances[2])
    np.testing.assert_allclose(game.options(*chances)[1], second)


def test_regret_is_what_is_won_by_changing_alone():
    game = classic.prisoners_dilemma(5, 3, 1, 0)
    assert game.regret("cooperate", "cooperate") == 2
    assert game.regret("betray", "betray") == 0


def test_symmetric_and_zero_sum():
    assert classic.hawk_dove().is_symmetric
    assert not classic.matching_pennies().is_symmetric
    assert not classic.volunteer(3).is_symmetric
    game = Game.zero_sum([[1, 2, 3]])
    np.testing.assert_array_equal(game.payoffs[0], -game.payoffs[1])


def test_restrict_keeps_the_names():
    game = classic.rock_paper_scissors().restrict([0, 2], [1])
    assert game.strategies == (("rock", "scissors"), ("paper",))
    np.testing.assert_array_equal(game.payoffs[0], [[-1], [1]])


def test_text():
    assert str(classic.volunteer(3)) == "<Game of 3 players with 2 x 2 x 2 strategies>"
    game = Game([[1]], [[2]], players=["Ana", "Leo"], strategies=[["go"], ["stay"]])
    profile = Profile(game, game.mixed("go", "stay"))
    assert str(profile) == "player Ana: go 1 (gets 1)\nplayer Leo: stay 1 (gets 2)"


def test_public_good_and_volunteer():
    good = classic.public_good(players=4, factor=1.6)
    np.testing.assert_allclose(good.payoff(*["give"] * 4), 0.6)
    np.testing.assert_allclose(good.payoff("keep", *["give"] * 3), [1.2, 0.2, 0.2, 0.2])
    group = classic.volunteer(players=3, benefit=2, cost=1)
    np.testing.assert_allclose(group.payoff("help", "wait", "wait"), [1, 2, 2])
    np.testing.assert_allclose(group.payoff("wait", "wait", "wait"), 0)


@pytest.mark.parametrize(
    ("tables", "options"),
    [
        ([[[1, 2]]], {}),
        ([[[1, 2]], [[1], [2]]], {}),
        ([[1, 2], [1, 2]], {}),
        ([np.zeros((0, 2))] * 2, {}),
        ([[[np.nan]], [[1]]], {}),
        ([[[1, 2]]] * 2, {"strategies": [["a"], ["b"]]}),
        ([[[1, 2]]] * 2, {"strategies": [["a"], ["b", "b"]]}),
        ([[[1, 2]]] * 2, {"players": ["Ana"]}),
    ],
)
def test_wrong_games(tables, options):
    with pytest.raises(ValueError, match=r"."):
        Game(*tables, **options)


@pytest.mark.parametrize(
    "profile", [("rock",), ("rock", "lizard"), ([1, 0], 0), ([0.5, 0.6, 0], 0), ([2, -1, 0], 0)]
)
def test_wrong_profiles(profile):
    with pytest.raises(ValueError, match=r"."):
        classic.rock_paper_scissors().payoff(*profile)


def test_wrong_classic_games():
    for make in (
        lambda: classic.prisoners_dilemma(1, 2, 3, 4),
        lambda: classic.stag_hunt(1, 2),
        lambda: classic.volunteer(1),
        lambda: Game.symmetric([[1, 2]]),
    ):
        with pytest.raises(ValueError, match=r"."):
            make()
