"""Games that come from the growth of mixtures."""

from __future__ import annotations

import numpy as np
import pytest

from gametheorykit import growth_rate, measure

GAME = np.array([[1.0, 3.0, 0.5], [2.0, 1.5, 1.0], [0.2, 2.5, 2.0]])


def test_without_noise_it_is_exact() -> None:
    shares = np.random.default_rng(0).dirichlet(np.ones(3), 20)
    found = measure(shares, shares @ GAME.T, ["a", "b", "c"])
    np.testing.assert_allclose(found.game.payoffs[0], GAME, atol=1e-10)
    assert found.errors.max() < 1e-10
    np.testing.assert_array_equal(found.invades()[~np.eye(3, dtype=bool)], [1, 0, 1, 0, 0, 1])


def test_the_errors_are_right() -> None:
    """In many experiments the real number is inside two errors about 95 % of the times."""
    random = np.random.default_rng(1)
    inside = []
    for _ in range(300):
        share = random.random(40)
        shares = np.column_stack([share, 1 - share])
        noise = random.normal(size=(40, 2)) * (0.1 + 0.4 * shares)
        found = measure(shares, shares @ GAME[:2, :2].T + noise)
        inside.append(np.abs(found.game.payoffs[0] - GAME[:2, :2]) < 2 * found.errors)
    assert 0.91 < np.mean(inside) < 0.98


def test_the_outcomes() -> None:
    share = np.linspace(0, 1, 9)
    shares = np.column_stack([share, 1 - share])
    ends = {
        "a wins": [[2, 3], [1, 1]],
        "b wins": [[1, 1], [2, 3]],
        "they live together": [[1, 3], [2, 1]],
        "the most common one wins": [[3, 1], [1, 3]],
    }
    noise = np.random.default_rng(2).normal(size=(9, 2)) * 1e-3
    for name, table in ends.items():
        found = measure(shares, shares @ np.array(table).T + noise, ["a", "b"]).outcomes()
        assert found[name] > 0.99
        assert sum(found.values()) == pytest.approx(1)


def test_the_growth() -> None:
    time = np.arange(10)
    sizes = np.exp(np.outer(time, [0.1, -0.2])) * 50
    sizes[4, 0] = 3000  # a wrong image
    sizes[6, 1] = 0
    np.testing.assert_allclose(growth_rate(time, sizes), [0.1, -0.2])
    assert np.isnan(growth_rate(time, np.zeros(10)))


def test_what_is_not_an_experiment() -> None:
    shares = np.array([[1, 0], [0.5, 0.5], [0, 1.0]])
    with pytest.raises(ValueError, match="one row for each"):
        measure(shares, shares[:, 0])
    with pytest.raises(ValueError, match="add to 1"):
        measure(2 * shares, shares)
    with pytest.raises(ValueError, match="not enough"):
        measure(shares[[1, 1, 1, 1]], shares[[0, 1, 1, 2]])
    with pytest.raises(ValueError, match="two strategies"):
        measure(np.tile(np.eye(3), (3, 1)), np.tile(GAME, (3, 1))).outcomes()
    with pytest.raises(ValueError, match="each time"):
        growth_rate([0, 1], [1, 2, 3])
