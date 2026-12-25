import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gametheorykit import Choices, Game, People, cross_validate, fit
from gametheorykit.people import NUMBERS

RNG = np.random.default_rng(3)


def read():
    """The games of Zhu, Peterson, Enke and Griffiths (2025), with 93 460 decisions."""
    file = Path(__file__).parent.parent / "benchmarks" / "zhu2025.csv"
    rows = np.genfromtxt(file, delimiter=",", skip_header=1)
    games = [Game(row[:4].reshape(2, 2), row[4:8].reshape(2, 2)) for row in rows]
    each = 93460 / 2416
    counts = [[(each * one, each * (1 - one)) for one in row[8:]] for row in rows]
    return Choices(games, counts)


def by_hand(mine, other, people):
    """The model for two players and two strategies, one number at a time."""

    def choose(value, chances, precision):
        apart = [value[0][j] - value[1][j] for j in (0, 1)]
        mean = sum(c * d for c, d in zip(chances, apart, strict=True))
        size = sum(c * abs(d) for c, d in zip(chances, apart, strict=True))
        return 1 / (1 + math.exp(-precision * mean / size**people.size))

    r, f = people.curve, people.fairness
    x = [[mine[i][j] ** r for j in (0, 1)] for i in (0, 1)]
    z = [[other[i][j] ** r for j in (0, 1)] for i in (0, 1)]
    both = [[(x[i][j] + z[i][j] - f * abs(x[i][j] - z[i][j])) / 2 for j in (0, 1)] for i in (0, 1)]
    total = 0.0
    for part, me, them in ((1 - people.team, x, z), (people.team, both, both)):
        turned = [[them[i][j] for i in (0, 1)] for j in (0, 1)]
        left = choose(turned, (0.5, 0.5), people.belief)
        total += part * choose(me, (left, 1 - left), people.precision)
    return total


def test_two_players_by_hand():
    people = People()
    for _ in range(20):
        mine, other = RNG.integers(1, 51, (2, 2, 2)).astype(float)
        found = people.play(Game(mine, other))
        assert found[0][0] == pytest.approx(by_hand(mine, other, people), rel=1e-12)
        assert found[1][0] == pytest.approx(by_hand(other.T, mine.T, people), rel=1e-12)


def test_levels_of_three_players():
    game = Game(*RNG.normal(size=(3, 2, 3, 2)))
    chances = [np.full(size, 1 / size) for size in game.shape]
    for steps in range(4):
        found = People.level(steps, 0.7).play(game)
        for one, exact in zip(found.strategies, chances, strict=True):
            np.testing.assert_allclose(one, exact, rtol=1e-12)
        weights = [np.exp(0.7 * one) for one in game.options(*chances)]
        chances = [one / one.sum() for one in weights]


def test_the_order_and_the_names_do_not_matter():
    first, second, third = RNG.integers(1, 51, (3, 3, 2, 4)).astype(float)
    found = People().play(Game(first, second, third))
    order = [2, 0, 1]
    moved = People().play(Game(first[order], second[order], third[order]))
    np.testing.assert_allclose(moved[0], found[0][order], rtol=1e-12)
    np.testing.assert_allclose(moved[2], found[2], rtol=1e-12)
    turned = [np.moveaxis(one, 0, 2) for one in (second, third, first)]
    np.testing.assert_allclose(People().play(Game(*turned))[2], found[0], rtol=1e-12)


def test_the_team_wants_the_same_result():
    game = Game([[20, 9], [30, 1]], [[30, 20], [1, 0]])
    selfish, team = (People(team=one, precision=50, belief=None).play(game) for one in (0, 1))
    assert selfish[0][1] > 0.99
    assert team[0][0] > 0.99
    # With three players: the mean minus the mean difference of the three pairs.
    values = People(curve=1, fairness=0.5)._together(np.array([1.0, 2.0, 6.0]).reshape(1, 3, 1))
    np.testing.assert_allclose(values.ravel(), 3 - 0.5 / 2 * (1 + 4 + 5) / 3)


def test_units_and_limits():
    cents = Game(*RNG.integers(-50, 51, (2, 3, 3)).astype(float))
    euros = Game(*cents.payoffs / 100)
    np.testing.assert_allclose(People(unit=100).play(euros)[0], People().play(cents)[0], rtol=1e-12)
    same = Game(np.ones((2, 3)), np.ones((2, 3)))
    np.testing.assert_allclose(People().play(same)[1], 1 / 3)
    np.testing.assert_allclose(People(precision=0).play(cents)[0], 1 / 3)
    for wrong in ({"steps": -1}, {"steps": 1.5}, {"curve": 0}, {"unit": 0}, {"team": 1.1}):
        with pytest.raises(ValueError, match=r"steps|positive|team"):
            People(**wrong)


def test_real_people():
    choices = read()
    assert (len(choices), choices.people) == (1208, 93460)
    assert choices.random == pytest.approx(math.log(2))
    score = People().score(choices)
    assert score.error == pytest.approx(0.00685, abs=2e-5)
    assert score.share == pytest.approx(0.959, abs=1e-3)
    # The usual model is far. Its published error is 0.0260 +- 0.0006.
    assert People.level(2, 0.112).score(choices).error == pytest.approx(0.0256, abs=1e-4)
    found = fit(choices)
    for name in NUMBERS:
        assert getattr(found.people, name) == pytest.approx(getattr(People(), name), abs=3e-3)
        assert 0 < found.errors[name] < 0.06
    assert "team" in str(found)
    assert "95.9%" in str(found)


def test_fit_finds_the_model_that_made_the_choices():
    games = [Game(*RNG.integers(1, 51, (2, 2, 3)).astype(float)) for _ in range(120)]
    games += [Game(*RNG.integers(1, 51, (3, 2, 2, 2)).astype(float)) for _ in range(60)]
    exact = People(1.1, 0.5, 0.7, 0.4, 0.25, 0.9)
    counts = [[100 * one for one in exact.play(game).strategies] for game in games]
    found = fit(Choices(games, counts))
    for name in NUMBERS:
        assert getattr(found.people, name) == pytest.approx(getattr(exact, name), rel=1e-3)
    some = fit(Choices(games, counts), replace(exact, precision=1.0), ["precision"])
    assert some.people.precision == pytest.approx(1.1, rel=1e-4)
    assert list(some.errors) == ["precision"]
    # In the usual model the others make the same mistakes, and with a free belief they do not.
    usual = People.level(2, 0.1)
    same = fit(Choices(games, counts), usual, ["precision"])
    other = fit(Choices(games, counts), usual, ["precision", "belief"])
    assert same.people.belief is None
    assert other.score.loss < same.score.loss


def test_errors_are_the_spread_of_the_fits():
    games = [Game(*RNG.integers(1, 51, (2, 2, 2)).astype(float)) for _ in range(150)]
    exact = People()
    plays = [exact.play(game).strategies for game in games]
    fits = [
        fit(Choices(games, [[RNG.multinomial(40, one) for one in play] for play in plays]))
        for _ in range(60)
    ]
    for name in ("team", "curve"):
        values = [getattr(one.people, name) for one in fits]
        error = np.mean([one.errors[name] for one in fits])
        assert np.std(values) == pytest.approx(error, rel=0.35)
        assert np.mean(values) == pytest.approx(getattr(exact, name), abs=4 * error / 60**0.5)


def test_scores():
    games = [Game(*RNG.normal(size=(2, 2, 3))) for _ in range(12)]
    choices = Choices(games, [([30, 10], None)] * 12)
    assert (choices.people, choices.seen) == (480, 12)
    nobody = People(precision=0).score(choices)
    assert nobody.loss == pytest.approx(math.log(2)) == choices.random
    assert nobody.share == pytest.approx(0, abs=1e-12)
    assert nobody.error == pytest.approx(0.25**2)
    entropy = -(0.75 * math.log(0.75) + 0.25 * math.log(0.25))
    assert choices.best == pytest.approx(entropy + 1 / 80)
    # In new games the model is worse than in the games of the fit.
    data = read().only(np.arange(100))
    assert cross_validate(data, parts=5).loss > fit(data).score.loss
    assert len(data.only(np.arange(100) < 7)) == 7


def test_wrong_choices():
    game = Game(np.eye(2), np.eye(2))
    for counts in ([], [([1, 2],)], [([1, 2, 3], None)], [([1, -2], None)], [(None, None)]):
        with pytest.raises(ValueError, match=r"count|nobody"):
            Choices([game], counts)
    choices = Choices([game], [([1, 2], None)])
    with pytest.raises(ValueError, match="free"):
        fit(choices, free=["luck"])
    with pytest.raises(ValueError, match="parts"):
        cross_validate(choices)
