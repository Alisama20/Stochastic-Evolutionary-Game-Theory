import numpy as np
import pytest

from gametheorykit import Game, classic, quantal_response


@pytest.mark.parametrize("shape", [(2, 2), (3, 4), (2, 3, 2), (2, 2, 2, 2)])
def test_each_strategy_has_the_right_probability(shape):
    game = Game(*np.random.default_rng(1).normal(size=(len(shape), *shape)))
    for precision in (0.0, 0.5, 3.0):
        found = quantal_response(game, precision)
        for chances, options in zip(found.strategies, game.options(*found.strategies), strict=True):
            exact = np.exp(precision * options)
            np.testing.assert_allclose(chances, exact / exact.sum(), rtol=1e-9)


# Two of the games of Selten and Chmura (2008), with the values of Brunner, Camerer and Goeree.
@pytest.mark.parametrize(
    ("first", "second", "up", "left"),
    [
        ([[10, 0], [9, 10]], [[8, 18], [9, 8]], 0.042, 0.637),
        ([[9, 3], [6, 11]], [[7, 16], [7, 5]], 0.154, 0.579),
    ],
)
def test_published_values(first, second, up, left):
    found = quantal_response(Game(first, second), 1.045)
    np.testing.assert_allclose([found[0][0], found[1][0]], [up, left], atol=6e-4)


def test_the_units_go_with_the_precision():
    game = classic.battle_of_the_sexes()
    other = Game(*1000 * game.payoffs)
    for one, two in zip(
        quantal_response(game, 1).strategies, quantal_response(other, 1e-3).strategies, strict=True
    ):
        np.testing.assert_allclose(one, two)


def test_wrong_precision():
    with pytest.raises(ValueError, match="negative"):
        quantal_response(classic.stag_hunt(), -1)
