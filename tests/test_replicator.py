import numpy as np
import pytest

from gametheorykit import Game, classic, replicator, rest_points


def test_a_constant_advantage_gives_a_logistic_curve():
    time = np.linspace(0, 20, 5)
    shares = replicator([[1.5, 1.5], [1, 1]], start=[0.01, 0.99], time=time)
    exact = 1 / (1 + 99 * np.exp(-0.5 * time))
    np.testing.assert_allclose(shares[:, 0], exact, rtol=1e-8)
    np.testing.assert_allclose(shares.sum(axis=1), 1)


def test_rock_paper_scissors_goes_around():
    shares = replicator(classic.rock_paper_scissors(), [0.5, 0.3, 0.2], np.linspace(0, 60, 9))
    np.testing.assert_allclose(shares.prod(axis=1), 0.03, rtol=1e-6)


@pytest.mark.parametrize(("win", "stable"), [(2, True), (1, False), (0.5, False)])
def test_the_centre_of_rock_paper_scissors(win, stable):
    found = rest_points(classic.rock_paper_scissors(win, lose=1))
    assert len(found) == 4
    np.testing.assert_allclose(found[-1].shares, 1 / 3)
    np.testing.assert_allclose(found[-1].growth, (1 - win) / 6, atol=1e-12)
    assert found[-1].stable == stable


def test_the_growth_near_a_corner():
    # A few of the second strategy among the first one grow with the difference of the payoffs.
    found = rest_points([[1, 5], [1.25, 2]])
    np.testing.assert_allclose(found[0].growth, 0.25)
    table = np.array([[1, 5], [1.25, 2]])
    np.testing.assert_allclose(table @ found[-1].shares, table[0] @ found[-1].shares)


def test_lines_of_rest_points_and_one_strategy():
    assert [one.growth for one in rest_points([[1, 1], [1, 1]])] == [0, 0]
    assert rest_points([[1]])[0].stable


def test_wrong_values():
    game = classic.hawk_dove()
    for start, time in (([1, 1], [0, 1]), ([1], [0, 1]), ([0.5, 0.5], [1, 0]), ([1, 0], [-1, 0])):
        with pytest.raises(ValueError, match=r"."):
            replicator(game, start, time)
    with pytest.raises(ValueError, match="symmetric"):
        rest_points(Game([[1, 2]], [[1, 2]]))
