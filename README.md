# gametheorykit

[![CI](https://github.com/Alisama20/gametheorykit/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/gametheorykit/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/gametheorykit)](https://pypi.org/project/gametheorykit/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Alisama20/gametheorykit/blob/main/examples/gametheorykit.ipynb)

**Game theory in Python: what rational players do, what real people do, and what evolution does.**

Prices, auctions, traffic, penalties, bacteria and tumours are games: what is best for you depends on what the others do. Write the game once, and `gametheorykit` solves it in three ways. It only needs NumPy and SciPy.

<img width="820" alt="Twelve games played by 864 people. The Nash equilibrium is far from what many of them do, and the quantal response with one number is close in all the games" src="docs/images/experiments.png">

- **Any number of players.** All the equilibria of two players, and one equilibrium of any game.
- **Real people**: the professionals of a penalty play the equilibrium, and most people make mistakes. The quantal response has one number for these. With it the mean squared distance to 864 people is 5 times smaller than with Nash.
- **Agreements**: what a traffic light can do and an equilibrium cannot.
- **Evolution, exact.** The probability that a new strategy wins, and how long it takes, without simulations. Also when the environment changes.
- **Numbers that you can trust.** The same equilibria as two other libraries in 472 random games, and the published values of experiments and curves. See the [table](#accuracy).

## Installation

```bash
pip install gametheorykit
```

## Quick start

A penalty is a game. The kicker chooses a side and the goalkeeper too. The table says how many of 100 penalties are goals, in professional leagues [1]:

```python
import gametheorykit as gt

penalty = gt.Game.zero_sum(
    [[58.30, 94.97], [92.91, 69.92]],
    strategies=[["weak side", "strong side"]] * 2,
    players=["kicker", "goalkeeper"],
)
print(gt.equilibrium(penalty))
# player kicker: weak side 0.3854, strong side 0.6146 (gets 79.57)
# player goalkeeper: weak side 0.4199, strong side 0.5801 (gets -79.57)
```

The theory says that the kicker has to use the weak side 38.5 % of the times, and the goalkeeper has to go there 42.0 %. In 1417 real penalties they did it 40.0 % and 42.3 %.

Other games have several equilibria. Ana and Leo want to go out together, but each one prefers a different place:

```python
game = gt.Game(
    [[3, 0], [0, 2]],  # what Ana gets
    [[2, 0], [0, 3]],  # what Leo gets
    strategies=[["opera", "football"]] * 2,
    players=["Ana", "Leo"],
)
for one in gt.equilibria(game):
    print(one, "\n")
# player Ana: opera 1 (gets 3)
# player Leo: opera 1 (gets 2)
#
# player Ana: football 1 (gets 2)
# player Leo: football 1 (gets 3)
#
# player Ana: opera 0.6, football 0.4 (gets 1.2)
# player Leo: opera 0.4, football 0.6 (gets 1.2)
```

The same game answers other questions:

```python
gt.equilibrium(game)  # only one, for large games or more players
gt.quantal_response(game, precision=1)  # what people do if they make mistakes
gt.correlated(game)  # the best agreement that both want to keep
gt.undominated(game)  # without the strategies that are never a good idea
game.regret("opera", "football")  # 2, the most that one can win by changing alone
```

`gt.classic` has the best known games: the prisoner's dilemma, hawk and dove, the stag hunt, rock, paper and scissors, the public good and more. `gt.Game.symmetric` and `gt.Game.zero_sum` need only one table.

## Most people are not perfect

In an equilibrium nobody makes mistakes. In the quantal response [2] a player makes more mistakes when they are cheap, and all the players know it. The figure above is the experiment of Selten and Chmura [3, 4]: twelve games, 864 people, 200 rounds. One number for everyone is enough:

```python
from scipy.optimize import minimize_scalar


def distance(precision):  # from the theory to what the people did in all the games
    found = [gt.quantal_response(game, precision) for game in games]
    return sum((one[0][0] - up) ** 2 for one, up in zip(found, people))


precision = minimize_scalar(distance, bounds=(0.1, 5), method="bounded").x
```

The complete one is [`experiments.py`](benchmarks/experiments.py). It finds a precision of 1.048, and the published one is 1.05.

## Will anybody help?

Some people see an accident. One call is enough, but each one prefers that another one calls [5]. This is a game of as many players as people:

```python
game = gt.classic.volunteer(players=5, benefit=1, cost=0.2)
gt.equilibrium(game)[0]  # [0.331, 0.669]: help and wait
```

<img width="820" alt="With more people each one helps less. In the equilibrium it is more and more likely that nobody helps, and with some mistakes less and less" src="docs/images/bystanders.png">

With more people each one helps less, and this is true in experiments. The equilibrium also says that it is more and more likely that nobody helps. In experiments it is the opposite, and the mistakes explain it [6].

## Evolution

Now nobody thinks. The strategies that win more have more children, or more people copy them.

```python
animals = gt.classic.hawk_dove(value=2, cost=3)

gt.replicator(animals, start=[0.1, 0.9], time=[0, 5, 50])  # a very large population
gt.rest_points(animals)[-1]  # 2/3 of hawks, and it is stable

population = gt.Population(animals, size=100, selection=0.5)
found = population.fixation("hawk", among="dove")
found.probability  # 0.389, that one hawk ends with all the doves
found.time  # 381 generations
```

`stationary` and `long_run` say what happens with mutations, and `simulate` follows some populations.

### The environment changes

A new bacterium can be better with one food and worse with another one. Give several games, and the probability of going from one to another in each step:

```python
calm = gt.Game.symmetric([[1, 1.5], [1.9, 1]])
storm = gt.Game.symmetric([[1, 0.5], [0.1, 1]])
switching = [[0.99, 0.01], [0.01, 0.99]]
population = gt.Population([calm, storm], size=50, selection=0.5, switching=switching)
population.fixation(0, among=1).probability  # [0.0281, 0.0193], if it begins in calm or in storm
```

<img width="860" alt="Probability that a mutant wins and the time that it needs, against how fast the environment changes, equal to the published points. And the mean payoff that a risky strategy needs to be as good as a safe one" src="docs/images/changing_environment.png">

The points of the first two plots are of Ashcroft, Altrock and Galla [7]. The mutant has its best chance when the environment changes neither too fast nor too slowly. In the last plot one strategy is risky and the other one always wins 1. If the bad days are rare, the risky one can win even with a mean below 1.

### A tumour is a game too

Two kinds of cells keep the bones, one that removes and one that builds. The cells of the multiple myeloma help the first ones and stop the second ones [8]:

<img width="860" alt="Three triangles with the evolution of three kinds of cells. With little help the tumour disappears, with more it depends on its size, and with a lot it always grows" src="docs/images/bone_cancer.png">

The black points are stable. In the second case a treatment does not have to kill all the tumour: it is enough to cross the line. See [`bone_cancer.py`](examples/bone_cancer.py). It is a model with three numbers, to understand and not to treat anybody.

## Accuracy

| | Result | Compared with |
|---|---|---|
| All the equilibria of 472 random games, from 2 × 2 to 9 × 9 | the same | Nashpy 0.0.43 and PyGambit 16.7 |
| Quantal response of 30 games of three players | 3 × 10⁻¹⁰ apart | PyGambit 16.7 |
| Equilibrium of a penalty | 0.0001 apart, their rounding | published values [1] |
| Equilibria of twelve games | 0.0005 apart, their rounding | published values [3] |
| Quantal response of the same games | 0.0007 apart | published values, with three decimals [4] |
| Probability to win in a changing environment, 40 points | 0.03 % | published curves [7] |
| Time to win, 40 points | 0.01 % | published curves [7] |
| Volunteers, from 3 to 9 players | 10⁻¹² | exact [5] |
| A probability of 5 × 10⁻⁶⁷ | 10⁻¹¹ | exact |

The scripts are in [`benchmarks/`](benchmarks), and [`docs/method.md`](docs/method.md) explains the methods and their limits.

It is fast enough to explore: all the equilibria of a 10 × 10 game take 0.4 s, one equilibrium of a 200 × 200 game less than 1 s, and the fixation in a population of 5000 with two environments 0.2 s.

## Other libraries

- [Gambit](https://www.gambit-project.org) has more methods, and games where the players move in turns. This package does not have them yet.
- [Nashpy](https://nashpy.readthedocs.io) is for two players, and it is very good to learn how the methods work.
- [EGTtools](https://egttools.readthedocs.io) has simulations of large populations in C++, and many strategies for repeated games.

I made this one to go from the equilibrium to the people and to the evolution with the same game, with exact results also when the environment changes.

## The original work

The report studies a mutant in a changing environment, and the game of the myeloma: [English](report-en.pdf), [Spanish](report-es.pdf). The sources are in [`latex`](latex). Its figures come from the first version of the code, with simulations. The first version is in the tag [`coursework`](https://github.com/Alisama20/gametheorykit/tree/coursework).

## References

1. I. Palacios-Huerta, [Professionals play minimax](https://doi.org/10.1111/1467-937X.00249), Rev. Econ. Stud. 70, 395 (2003).
2. R. D. McKelvey, T. R. Palfrey, [Quantal response equilibria for normal form games](https://doi.org/10.1006/game.1995.1023), Games Econ. Behav. 10, 6 (1995).
3. R. Selten, T. Chmura, [Stationary concepts for experimental 2x2-games](https://doi.org/10.1257/aer.98.3.938), Am. Econ. Rev. 98, 938 (2008).
4. C. Brunner, C. F. Camerer, J. K. Goeree, [Stationary concepts for experimental 2 × 2 games: comment](https://doi.org/10.1257/aer.101.2.1029), Am. Econ. Rev. 101, 1029 (2011).
5. A. Diekmann, [Volunteer's dilemma](https://doi.org/10.1177/0022002785029004003), J. Confl. Resolut. 29, 605 (1985).
6. J. K. Goeree, C. A. Holt, A. M. Smith, [An experimental examination of the volunteer's dilemma](https://doi.org/10.1016/j.geb.2017.01.002), Games Econ. Behav. 102, 303 (2017).
7. P. Ashcroft, P. M. Altrock, T. Galla, [Fixation in finite populations evolving in fluctuating environments](https://doi.org/10.1098/rsif.2014.0663), J. R. Soc. Interface 11, 20140663 (2014).
8. D. Dingli, F. A. C. C. Chalub, F. C. Santos, S. Van Segbroeck, J. M. Pacheco, [Cancer phenotype as the outcome of an evolutionary game between normal and malignant cells](https://doi.org/10.1038/sj.bjc.6605288), Br. J. Cancer 101, 1130 (2009).

## Contributing

Games with data of real people or animals are very welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and the [issues](https://github.com/Alisama20/gametheorykit/issues).

To cite the package, use [CITATION.cff](CITATION.cff).

## Author

**A. S. Amari Rabah**

The code of the package is by A. S. Amari Rabah. The report is by A. S. Amari Rabah and A. Rodríguez Garrido.

Project began as part of the coursework for *Physics of Complex Systems* — Bachelor's Degree in Physics, University of Granada, Spain.

## License

[MIT](LICENSE). It is for the package. The report belongs to its two authors.
