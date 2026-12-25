import numpy as np
import pytest

from gametheorykit import Game, classic, correlated, equilibria, undominated


def test_a_strategy_that_is_worse_than_a_mixture():
    # The third row loses against half of the first and half of the second one. No row beats it.
    # Without it the second column is better than the first one, and then the first row is worse.
    game = Game([[4, 0], [0, 4], [1, 1]], [[0, 1], [0, 1], [5, 0]])
    small = undominated(game)
    assert small.strategies == (("1",), ("1",))


def test_nothing_to_remove():
    game = classic.rock_paper_scissors()
    assert undominated(game).shape == (3, 3)
    assert undominated(classic.public_good(4)).shape == (1, 1, 1, 1)


def test_the_equilibria_are_the_same():
    random = np.random.default_rng(1)
    for _ in range(40):
        game = Game(*random.normal(size=(2, 4, 4)))
        small = undominated(game)
        assert len(equilibria(small)) == len(equilibria(game))


def test_the_agreement_of_aumann():
    # The best agreement gives 5.25 to each one. The best equilibrium gives 4.67 (Aumann, 1974).
    game = Game.symmetric([[6, 2], [7, 0]])
    found = correlated(game)
    np.testing.assert_allclose(found.payoffs, 5.25)
    best = max(one.payoffs.sum() for one in equilibria(game))
    np.testing.assert_allclose(best, 28 / 3)
    np.testing.assert_allclose(found.chances, [[0.5, 0.25], [0.25, 0]], atol=1e-9)


def test_nobody_wins_by_ignoring_the_agreement():
    game = Game(*np.random.default_rng(2).normal(size=(3, 2, 3, 2)))
    chances = correlated(game, weights=[1, 0, 2]).chances
    np.testing.assert_allclose(chances.sum(), 1)
    for player, table in enumerate(game.payoffs):
        told = np.moveaxis(chances, player, 0).reshape(game.shape[player], -1)
        gets = np.moveaxis(table, player, 0).reshape(game.shape[player], -1)
        change = told @ gets.T
        assert (change - np.diag(change)[:, None]).max() < 1e-9


def test_one_strategy_and_wrong_weights():
    np.testing.assert_allclose(correlated(Game([[1]], [[2]])).chances, 1)
    with pytest.raises(ValueError, match="weight"):
        correlated(classic.stag_hunt(), weights=[1, 2, 3])
