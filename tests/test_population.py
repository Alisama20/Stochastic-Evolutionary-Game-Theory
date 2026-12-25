import numpy as np
import pytest

from gametheorykit import Game, Population, classic

COEXISTENCE = Game.symmetric([[1, 1.5], [1.9, 1]])
COORDINATION = Game.symmetric([[1, 0.5], [0.1, 1]])


def logs_of_the_exact_formula(table, size, selection):
    """Return the logarithm of each term of the sum that gives the probability of fixation."""
    count = np.arange(1, size)
    mine = (count - 1) * table[0][0] + (size - count) * table[0][1]
    other = count * table[1][0] + (size - count - 1) * table[1][1]
    return np.append(0, np.cumsum(-selection * (mine - other) / (size - 1)))


@pytest.mark.parametrize("rule", ["moran", "fermi"])
@pytest.mark.parametrize("count", [1, 7])
def test_fixation_in_one_game(rule, count):
    table = [[1, 3], [2, 2.5]]
    terms = np.exp(logs_of_the_exact_formula(table, 40, 0.8))
    found = Population(table, size=40, selection=0.8, rule=rule).fixation(0, 1, count)
    np.testing.assert_allclose(found.probability, terms[:count].sum() / terms.sum(), rtol=1e-12)


def test_very_small_probabilities_keep_their_digits():
    table = [[1, 0], [0, 1]]
    logs = logs_of_the_exact_formula(table, 300, 2.0)
    exact = np.exp(-logs.max()) / np.exp(logs - logs.max()).sum()
    found = Population(table, size=300, selection=2.0).fixation(0, 1)
    assert exact < 1e-60
    np.testing.assert_allclose(found.probability, exact, rtol=1e-11)


def test_only_luck():
    # Without selection the probability is 1/N, and the time N - 1 generations.
    found = Population(classic.stag_hunt(), size=30, selection=0).fixation("stag", "hare")
    np.testing.assert_allclose([found.probability, found.time], [1 / 30, 29])
    # The time of the decision is a sum of 1/count (Kimura and Ohta).
    exact = (1 / np.arange(1, 30)).sum()
    np.testing.assert_allclose(found.decision, exact)


def test_published_environments():
    # Ashcroft, Altrock and Galla (2014), Fig. 3, at p+ = 0.01.
    switching = [[0.99, 0.01], [0.01, 0.99]]
    population = Population([COEXISTENCE, COORDINATION], 50, 0.5, switching=switching)
    found = population.fixation(0, 1)
    np.testing.assert_allclose(found.probability, [0.028133, 0.019257], rtol=2e-4)
    np.testing.assert_allclose(found.time, [46.255, 46.762], rtol=2e-4)


def test_games_that_are_equal_are_one_game():
    one = Population(COEXISTENCE, 20, 0.7, mutation=0.05)
    switching = [[0.5, 0.2, 0.3], [0.1, 0.8, 0.1], [0, 0.4, 0.6]]
    three = Population([COEXISTENCE] * 3, 20, 0.7, switching=switching, mutation=0.05)
    np.testing.assert_allclose(three.fixation(0, 1).probability, one.fixation(0, 1).probability)
    np.testing.assert_allclose(three.fixation(0, 1).time, one.fixation(0, 1).time)
    np.testing.assert_allclose(three.stationary().sum(axis=0), one.stationary())
    np.testing.assert_allclose(three.long_run(), one.long_run())


@pytest.mark.parametrize("rule", ["moran", "fermi"])
def test_the_stationary_chances_are_in_balance(rule):
    population = Population(COORDINATION, 60, 1.5, rule=rule, mutation=0.01)
    chances = population.stationary()
    up, down = population._rates(0, 1, 0.01)
    np.testing.assert_allclose(chances[:-1] * up[:-1, 0], chances[1:] * down[1:, 0], rtol=1e-9)
    np.testing.assert_allclose(chances.sum(), 1)


def test_the_stationary_chances_of_several_games():
    switching = np.array([[0.9, 0.1], [0.3, 0.7]])
    population = Population([COEXISTENCE, COORDINATION], 8, switching=switching, mutation=0.1)
    up, down = population._rates(0, 1, 0.1)
    steps = np.zeros((9, 2, 9, 2))
    for count in range(9):
        for game in range(2):
            stay = 1 - up[count, game] - down[count, game]
            for to, chance in ((count + 1, up), (count - 1, down)):
                if 0 <= to < 9:
                    steps[count, game, to] = chance[count, game] * switching[game]
            steps[count, game, count] = stay * switching[game]
    found = population.stationary()
    np.testing.assert_allclose(np.einsum("gc,cgdh->hd", found, steps), found, atol=1e-15)
    np.testing.assert_allclose(found.sum(axis=1), [0.75, 0.25])


def test_the_long_run_of_two_strategies():
    population = Population(classic.stag_hunt(), 20, 0.3)
    into, out = (population.fixation(*one).probability for one in ((0, 1), (1, 0)))
    np.testing.assert_allclose(population.long_run(), [into / (into + out), out / (into + out)])


def test_the_long_run_is_the_limit_of_rare_mutations():
    exact = Population(classic.stag_hunt(), 15, 0.5).long_run()
    found = Population(classic.stag_hunt(), 15, 0.5, mutation=1e-7).stationary()
    np.testing.assert_allclose([found[-1], found[0]], exact, rtol=1e-4)
    cycle = Population(classic.rock_paper_scissors(), 15).long_run()
    np.testing.assert_allclose(cycle, 1 / 3)
    np.testing.assert_allclose(Population([[1]], 5).long_run(), 1)


@pytest.mark.parametrize("rule", ["moran", "fermi"])
def test_the_simulations_agree(rule):
    switching = [[0.9, 0.1], [0.1, 0.9]]
    population = Population([COEXISTENCE, COORDINATION], 10, 1.0, switching=switching, rule=rule)
    exact = population.fixation(0, 1, count=3).probability[1]
    runs = 4000
    end = population.simulate([3, 7], 100, runs=runs, game=1, seed=1).counts[-1, :, 0]
    assert np.isin(end, (0, 10)).mean() > 0.99
    # Within four standard errors.
    assert abs((end == 10).mean() - exact) < 4 * np.sqrt(exact * (1 - exact) / runs)


@pytest.mark.parametrize("rule", ["moran", "fermi"])
def test_the_simulations_with_mutations_agree(rule):
    population = Population(COEXISTENCE, 10, 2.0, rule=rule, mutation=0.1)
    path = population.simulate([5, 5], 300, runs=500, seed=2)
    counts = path.counts[100:, :, 0]
    exact = population.stationary() @ np.arange(11)
    # The error of the mean, from the means of the populations.
    error = counts.mean(axis=0).std() / np.sqrt(500)
    assert abs(counts.mean() - exact) < 4 * error
    assert (path.counts.sum(axis=2) == 10).all()


def test_three_strategies_and_strong_selection():
    game = classic.rock_paper_scissors(win=1000, lose=1000)
    path = Population(game, 30, 100.0).simulate([10, 10, 10], 20, runs=3, seed=1)
    assert (path.counts >= 0).all()
    assert (path.counts.sum(axis=2) == 30).all()
    assert path.time[-1] == 20


@pytest.mark.parametrize(
    ("games", "options"),
    [
        (Game([[1, 2]], [[1, 2]]), {}),
        ([COEXISTENCE, classic.stag_hunt()], {"switching": np.eye(2)}),
        ([COEXISTENCE, COORDINATION], {}),
        ([COEXISTENCE, COORDINATION], {"switching": [[1.0]]}),
        ([COEXISTENCE, COORDINATION], {"switching": [[1, 1], [0, 1]]}),
        (COEXISTENCE, {"size": 1}),
        (COEXISTENCE, {"selection": -1}),
        (COEXISTENCE, {"rule": "chess"}),
        (COEXISTENCE, {"mutation": 2}),
    ],
)
def test_wrong_populations(games, options):
    with pytest.raises(ValueError, match=r"."):
        Population(games, **{"size": 10, **options})


def test_wrong_questions():
    population = Population(classic.stag_hunt(), 10)
    for ask in (
        lambda: population.fixation("stag", "stag"),
        lambda: population.fixation("stag", "rabbit"),
        lambda: population.fixation("stag", "hare", count=10),
        lambda: population.stationary(),
        lambda: Population(classic.rock_paper_scissors(), 10, mutation=0.1).stationary(),
        lambda: population.simulate([5, 4], 1),
        lambda: Population([COEXISTENCE] * 2, 9, switching=np.eye(2)).long_run(),
    ):
        with pytest.raises(ValueError, match=r"."):
            ask()
