import numpy as np
import pytest

from gametheorykit import Game, classic, equilibria, equilibrium, nash, pure_equilibria


def as_numbers(profiles):
    return sorted(tuple(np.round(np.concatenate(one.strategies), 6) + 0.0) for one in profiles)


def random_games(count, sizes, seed):
    random = np.random.default_rng(seed)
    for _ in range(count):
        yield Game(*random.normal(size=(2, *random.integers(1, sizes + 1, 2))))


def test_battle_of_the_sexes():
    found = equilibria(classic.battle_of_the_sexes(best=3, other=2))
    exact = [(1, 0, 1, 0), (0, 1, 0, 1), (0.6, 0.4, 0.4, 0.6)]
    assert as_numbers(found) == sorted(exact)
    np.testing.assert_allclose(found[-1].payoffs, [1.2, 1.2])


def test_pure_equilibria():
    assert len(pure_equilibria(classic.stag_hunt())) == 2
    assert pure_equilibria(classic.rock_paper_scissors()) == []
    # In a group of three, any one of them can be the volunteer.
    found = pure_equilibria(classic.volunteer(3))
    assert sorted(sum(one[player][0] for player in range(3)) for one in found) == [1, 1, 1]


def test_random_games_have_an_odd_number_of_equilibria():
    for game in random_games(150, 5, seed=1):
        found = equilibria(game)
        assert len(found) % 2 == 1
        assert max(one.regret for one in found) < 1e-9
        assert as_numbers([equilibrium(game)])[0] in as_numbers(found)
        assert set(as_numbers(pure_equilibria(game))) <= set(as_numbers(found))


def test_games_with_many_ties():
    random = np.random.default_rng(2)
    for _ in range(150):
        game = Game(*random.integers(0, 3, (2, *random.integers(2, 5, 2))))
        found = equilibria(game)
        assert found
        assert max(one.regret for one in found) < 1e-9
        assert equilibrium(game).regret < 1e-9


def test_the_corners_of_a_line_of_equilibria():
    # The first player does not care, and the second one prefers the left if a >= 1/2.
    game = Game([[1, 0], [1, 0]], [[1, 0], [0, 1]])
    exact = [(0, 1, 0, 1), (0.5, 0.5, 0, 1), (0.5, 0.5, 1, 0), (1, 0, 1, 0)]
    assert as_numbers(equilibria(game)) == exact


def test_zero_sum_games_have_one_value():
    random = np.random.default_rng(3)
    for _ in range(20):
        table = random.normal(size=random.integers(2, 30, 2)) * 1000
        one = equilibrium(Game.zero_sum(table))
        assert one.regret < 1e-6
        # The worst case of the first player is the best case of the second one.
        np.testing.assert_allclose((one[0] @ table).min(), (table @ one[1]).max(), atol=1e-6)


def test_the_penalties_of_the_professionals():
    # Palacios-Huerta (2003), with 1417 penalties.
    found = equilibrium(Game.zero_sum([[58.30, 94.97], [92.91, 69.92]]))
    np.testing.assert_allclose([found[0][0], found[1][0]], [0.3854, 0.4199], atol=5.1e-5)


def test_the_units_do_not_matter():
    game = Game(*np.random.default_rng(4).normal(size=(2, 4, 4)))
    other = Game(game.payoffs[0] * 1e6 - 3e6, game.payoffs[1] * 1e-6 + 2e-6)
    assert as_numbers(equilibria(game)) == as_numbers(equilibria(other))


def test_a_large_game():
    assert equilibrium(Game(*np.random.default_rng(5).normal(size=(2, 80, 80)))).regret < 1e-9


def test_a_group_where_one_has_to_help():
    # Each one waits with the probability (cost / benefit)^(1 / (players - 1)).
    for players in (3, 4, 6):
        found = equilibrium(classic.volunteer(players, benefit=2, cost=1))
        waits = [one[1] for one in found.strategies]
        np.testing.assert_allclose(waits, 0.5 ** (1 / (players - 1)), rtol=1e-12)


@pytest.mark.parametrize("seed", range(4))
def test_random_games_of_many_players(seed):
    random = np.random.default_rng(seed)
    for _ in range(10):
        shape = tuple(random.integers(2, 4, random.integers(3, 5)))
        assert equilibrium(Game(*random.normal(size=(len(shape), *shape)))).regret < 1e-9


def test_without_the_method_of_lemke_and_howson(monkeypatch):
    monkeypatch.setattr(nash, "_lemke_howson", lambda game: iter(()))
    found = equilibrium(classic.battle_of_the_sexes())
    assert found.regret < 1e-9


def test_too_large_or_with_too_many_players():
    with pytest.raises(ValueError, match="two players"):
        equilibria(classic.volunteer(3))
    with pytest.raises(ValueError, match="too large"):
        equilibria(Game(*np.zeros((2, 20, 20))))
