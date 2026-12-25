# gametheorykit

[![CI](https://github.com/Alisama20/gametheorykit/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/gametheorykit/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/gametheorykit)](https://pypi.org/project/gametheorykit/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Alisama20/gametheorykit/blob/main/examples/gametheorykit.ipynb)

**Game theory in Python: what rational players do, what real people do, and what evolution does.**

Prices, auctions, traffic, penalties, bacteria and tumours are games: what is best for you depends on what the others do. Write the game once, and `gametheorykit` solves it in three ways. It only needs NumPy and SciPy.

<img width="860" alt="What 4673 people chose in 1208 games against two models. The usual one is far from many of the points, and the model with two kinds of people is close to all. Its error is 0.0069, and the published ones are 0.0260 for the usual model and 0.0073 for a neural network" src="docs/images/new_games.png">

- **Real people, with the accuracy of a neural network.** What will they do in a game that they have never seen? A model with 6 numbers, from 93 460 decisions, and you can read what each number means.
- **Your own experiment.** `fit` finds the model behind the choices, with errors, and tests it with games that it has not seen.
- **Incentives.** The cheapest promise that makes real people choose what you want. Often it is not a prize but an insurance.
- **Any number of players, at the same time or in turns.** All the equilibria of two players, and one equilibrium of any game. A poker with 3900 ends takes 0.03 s.
- **From a laboratory to the game.** Mix two kinds of cells, measure how fast they grow, and `measure` finds the game that they play, with errors.
- **Fair shares.** How to share a cost or a profit in a group, so that nobody wants to leave.
- **Evolution, exact.** The probability that a new strategy wins, and how long it takes, without simulations. Also when the environment changes.
- **Numbers that you can trust.** The same equilibria as two other libraries in 472 random games, and the published values of experiments, curves and cells. See the [table](#accuracy).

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
gt.People().play(game)  # what people do the first time
gt.quantal_response(game, precision=1)  # and after many rounds
gt.correlated(game)  # the best agreement that both want to keep
gt.undominated(game)  # without the strategies that are never a good idea
game.regret("opera", "football")  # 2, the most that one can win by changing alone
```

`gt.classic` has the best known games: the prisoner's dilemma, hawk and dove, the stag hunt, rock, paper and scissors, the public good and more. `gt.Game.symmetric` and `gt.Game.zero_sum` need only one table.

## What will people do?

Two hunters can win 40 cents with a stag, if both go. A hare is always 30 cents. Both going for the stag is an equilibrium, and the best one, but people are not sure of the others:

```python
hunt = gt.Game.symmetric([[40, 0], [30, 30]], ["stag", "hare"])
print(gt.People().play(hunt))
# player 1: stag 0.2892, hare 0.7108 (gets 24.67)
# player 2: stag 0.2892, hare 0.7108 (gets 24.67)
```

`People` comes from an experiment with 4673 people, 1208 games and 93 460 decisions [2], where everyone saw each game only once. It has 6 numbers, and they say something:

| | | |
|---|---|---|
| `team` | 0.379 ± 0.007 | 38 % of the people play for the team: a result that is good for both, and fair. The others play for themselves |
| `fairness` | 0.61 ± 0.02 | how much the team dislikes that one wins more than the other |
| `precision` | 1.60 ± 0.05 | how well they choose |
| `belief` | 0.36 ± 0.02 | how well they think that the others choose. Much worse |
| `curve` | 0.63 ± 0.02 | the second euro is worth less than the first one |
| `size` | 0.62 ± 0.02 | 10 against 20 is easier than 110 against 120 |

In games that were not used in the fit, the mean squared error is 0.0069. The best model with a few numbers in the original article has 0.0181, their best theory with neural networks inside 0.0096, and a neural network alone 0.0073. One that I trained for longer has 0.0065. A perfect model would have 0.0044, because each game has only 39 people.

In 200 games with three strategies, of another group [3], the same numbers without any change are as good as the usual models fitted to those games.

### Your own experiment

Give the games and how many people chose each strategy:

```python
choices = gt.Choices(games, counts)  # counts: for each game, a list for each player
print(gt.fit(choices))
# precision    1.599 +- 0.048
# belief       0.356 +- 0.021
# curve        0.630 +- 0.017
# size         0.622 +- 0.019
# team         0.379 +- 0.007
# fairness     0.613 +- 0.018
# loss 0.5142, 95.9% of the way from random to the best
print(gt.cross_validate(choices))  # the same in games that were not used in the fit
# loss 0.5143, 95.8% of the way from random to the best
```

The classic models are special cases: `gt.People.level(2, precision=0.1)` is the level 2, and `free=["precision"]` changes only that number. The data and the script are in [`new_games.py`](benchmarks/new_games.py). In the 86 games of [`three_strategies.py`](benchmarks/three_strategies.py) that were played by students in a laboratory, only 9 % play for the team.

### How much do you have to pay?

You want that both go for the stag. In the theory you do not have to pay, because it is already an equilibrium. With people you do:

```python
found = gt.incentives(hunt, goal=["stag", "stag"], chance=0.8)
found.payments[0]  # [[0, 30], [0, 0]]
found.cost  # 8.4 cents for each hunt, on average
found.profile[0]  # [0.83, 0.17]
```

The cheapest promise is an insurance: 30 cents for who goes alone. A prize for everyone that goes costs 31 cents.

<img width="560" alt="People that go for the stag against the mean cost. With an insurance 83 % go with 8 cents, with a payment for all it needs more than 30, and with a prize only if both go it never arrives to 60 %" src="docs/images/insurance.png">

The best promise has two sides that you do not see in the table of the game: people trust more, and the insurance is almost never paid.

## After many rounds

People learn. After 200 rounds their choices are close to the quantal response equilibrium [4]: a player makes more mistakes when they are cheap, and all the players know it. In the experiment of Selten and Chmura [5, 6], with twelve games and 864 people, one number for everyone is enough:

<img width="760" alt="Twelve games played by 864 people. The Nash equilibrium is far from what many of them do, and the quantal response with one number is close in all the games" src="docs/images/experiments.png">

```python
gt.quantal_response(game, precision=1.05)
```

The mean squared distance to the people is 5 times smaller than with the equilibrium of Nash. See [`experiments.py`](benchmarks/experiments.py).

## In turns

Ana has 10 euros and makes an offer. If Leo says no, both get nothing:

```python
from gametheorykit import Turn, Tree

offer = Tree(
    Turn(
        "Ana",
        {
            "5 euros": Turn("Leo", {"yes": (5, 5), "no": (0, 0)}),
            "2 euros": Turn("Leo", {"yes": (8, 2), "no": (0, 0)}),
        },
    )
)
print(gt.equilibrium(offer))
# Ana: 2 euros 1
# Leo, after 5 euros: yes 1
# Leo, after 2 euros: yes 1
# Ana gets 8, Leo gets 2
```

`equilibrium` and `quantal_response` are the same functions as before, and the equilibrium never uses an empty threat. For the rest, `offer.game()` is the same game as a table.

A player may not see everything. In poker you do not see the other card. Write it with `sees`, that is what the player knows, and `Luck` for the cards: see [`classic.py`](src/gametheorykit/classic.py). In the poker of Kuhn, with three cards, the best plan bluffs:

```python
plan = gt.equilibrium(gt.classic.poker())
plan["second", "jack, check"]  # {'check': 0.67, 'bet': 0.33}: the worst card, and it bets
plan.payoffs[0]  # -0.0556: who begins loses 1/18 in each hand
```

Real people also make mistakes in turns. In the centipede game two players can take the larger part of the money, or pass and let it grow. In theory the first one takes it at once. In an experiment with four turns only 7 % did it [7]. `gt.quantal_response(gt.classic.centipede(4), 1.70)` gives the numbers of the article, and says 25 %: closer, but not good yet.

## Who pays what?

Three people share a taxi. Alone it costs 6, 12 and 42 euros, and all together 42:

```python
costs = {"Ana": 6, "Leo": 12, "Eva": 42}
taxi = gt.Coalitions(costs, lambda group: -max(costs[who] for who in group))
taxi.shapley()  # {'Ana': -2.0, 'Leo': -5.0, 'Eva': -35.0}
taxi.nucleolus()  # {'Ana': -3.0, 'Leo': -4.5, 'Eva': -34.5}
taxi.complaint({"Ana": -14, "Leo": -14, "Eva": -14})
# Ana and Leo leave: they pay 28 euros, 16 more than in their own taxi
```

With `shapley` each one pays what they add, on average. With `nucleolus` the group that complains most complains as little as possible. The Talmud shared the money of a man with three debts in this way, about 1500 years ago, and the rule was a mystery until 1985 [8].

`voting_power` says how often a vote changes the result. In 1958 Luxembourg had one of the 17 votes of the European Economic Community, and its power was exactly 0.

## Will anybody help?

Some people see an accident. One call is enough, but each one prefers that another one calls [9]. This is a game of as many players as people:

```python
game = gt.classic.volunteer(players=5, benefit=1, cost=0.2)
gt.equilibrium(game)[0]  # [0.331, 0.669]: help and wait
```

<img width="820" alt="With more people each one helps less. In the equilibrium it is more and more likely that nobody helps, and with some mistakes less and less" src="docs/images/bystanders.png">

With more people each one helps less, and this is true in experiments. The equilibrium also says that it is more and more likely that nobody helps. In experiments it is the opposite, and the mistakes explain it [10].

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

The points of the first two plots are of Ashcroft, Altrock and Galla [11]. The mutant has its best chance when the environment changes neither too fast nor too slowly. In the last plot one strategy is risky and the other one always wins 1. If the bad days are rare, the risky one can win even with a mean below 1.

### The game that cells play

Nobody knows what a cell wins, but you can measure how fast it grows. Put two kinds of cells together in different proportions, and the growth of each one is a line. The ends of the lines are the game:

```python
rates = 100 * gt.growth_rate(images, sizes)  # from the size of each population, in %
found = gt.measure(shares, rates, ["parental", "resistant"])
print(found)
#             parental       resistant
# parental    2.36 +- 0.16   3.33 +- 0.21
# resistant   3.11 +- 0.15   2.92 +- 0.15
found.outcomes()  # they live together: 95 %
```

<img width="860" alt="Growth of two kinds of lung cancer cells against the share of one of them, in four cases. The resistant cells win in three of them, and with fibroblasts and no drug the two lines cross and both live together" src="docs/images/cells.png">

These are cells of lung cancer in a laboratory [13]. Some are resistant to a drug and the others, the parental ones, are not. The resistant ones win without the drug too, but with healthy cells around, the fibroblasts, both live together. `measure` starts from the published sizes, finds the 16 numbers of the article, and adds how sure each end is. See [`cells.py`](benchmarks/cells.py).

### A tumour with three kinds of cells

Two kinds of cells keep the bones, one that removes and one that builds. The cells of the multiple myeloma help the first ones and stop the second ones [12]:

<img width="860" alt="Three triangles with the evolution of three kinds of cells. With little help the tumour disappears, with more it depends on its size, and with a lot it always grows" src="docs/images/bone_cancer.png">

The black points are stable. In the second case a treatment does not have to kill all the tumour: it is enough to cross the line. See [`bone_cancer.py`](examples/bone_cancer.py). It is a model with three numbers, to understand and not to treat anybody.

## Accuracy

| | Result | Compared with |
|---|---|---|
| All the equilibria of 472 random games, from 2 × 2 to 9 × 9 | the same | Nashpy 0.0.43 and PyGambit 16.7 |
| What people do in 1208 new games | error of 0.0069, a perfect model has 0.0044 | 0.0073, the neural network of the article [2] |
| The usual level 2 in the same games | error of 0.0258 | 0.0260 ± 0.0006, published [2] |
| Quantal response of 30 games of three players | 3 × 10⁻¹⁰ apart | PyGambit 16.7 |
| Poker of Leduc, 3900 ends | the same 8 digits | OpenSpiel [14] |
| 40 random games in turns | 3 × 10⁻¹³ | PyGambit 16.7 calculates the regret |
| Mistakes in turns, two centipede games | 0.001 apart, their rounding | published values [7] |
| Four games of cancer cells, 16 numbers | the same | published values [13] |
| Equilibrium of a penalty | 0.0001 apart, their rounding | published values [1] |
| Equilibria of twelve games | 0.0005 apart, their rounding | published values [5] |
| Quantal response of the same games | 0.0007 apart | published values, with three decimals [6] |
| Probability to win in a changing environment, 40 points | 0.03 % | published curves [11] |
| Time to win, 40 points | 0.01 % | published curves [11] |
| Volunteers, from 3 to 9 players | 10⁻¹² | exact [9] |
| A probability of 5 × 10⁻⁶⁷ | 10⁻¹¹ | exact |

The scripts are in [`benchmarks/`](benchmarks), and [`docs/method.md`](docs/method.md) explains the methods and their limits.

It is fast enough to explore: all the equilibria of a 10 × 10 game take 0.4 s, one equilibrium of a 200 × 200 game less than 1 s, and the fixation in a population of 5000 with two environments 0.2 s.

## Other libraries

- [Gambit](https://www.gambit-project.org) has more methods for games as a table and in turns, and a program with windows to draw them.
- [OpenSpiel](https://github.com/google-deepmind/open_spiel) is for computers that learn to play large games, as chess or go.
- [Nashpy](https://nashpy.readthedocs.io) is for two players, and it is very good to learn how the methods work.
- [EGTtools](https://egttools.readthedocs.io) has simulations of large populations in C++, and many strategies for repeated games.

I made this one to go from the equilibrium to the people and to the evolution with the same game, and to begin with data. I have not found another library that learns the people from an experiment, that looks for the cheapest incentives for them, or that measures the game of some cells with its errors.

## The original work

The report studies a mutant in a changing environment, and the game of the myeloma: [English](report-en.pdf), [Spanish](report-es.pdf). The sources are in [`latex`](latex). Its figures come from the first version of the code, with simulations. The first version is in the tag [`coursework`](https://github.com/Alisama20/gametheorykit/tree/coursework).

## References

1. I. Palacios-Huerta, [Professionals play minimax](https://doi.org/10.1111/1467-937X.00249), Rev. Econ. Stud. 70, 395 (2003).
2. J.-Q. Zhu, J. C. Peterson, B. Enke, T. L. Griffiths, [Capturing the complexity of human strategic decision-making with machine learning](https://doi.org/10.1038/s41562-025-02230-5), Nat. Hum. Behav. 9, 2114 (2025). [Data](https://osf.io/xrvaw), CC BY 4.0.
3. D. Fudenberg, A. Liang, [Predicting and understanding initial play](https://doi.org/10.1257/aer.20180654), Am. Econ. Rev. 109, 4112 (2019).
4. R. D. McKelvey, T. R. Palfrey, [Quantal response equilibria for normal form games](https://doi.org/10.1006/game.1995.1023), Games Econ. Behav. 10, 6 (1995).
5. R. Selten, T. Chmura, [Stationary concepts for experimental 2x2-games](https://doi.org/10.1257/aer.98.3.938), Am. Econ. Rev. 98, 938 (2008).
6. C. Brunner, C. F. Camerer, J. K. Goeree, [Stationary concepts for experimental 2 × 2 games: comment](https://doi.org/10.1257/aer.101.2.1029), Am. Econ. Rev. 101, 1029 (2011).
7. R. D. McKelvey, T. R. Palfrey, [Quantal response equilibria for extensive form games](https://doi.org/10.1023/A:1009905800005), Exp. Econ. 1, 9 (1998), with its [erratum](https://doi.org/10.1007/s10683-015-9471-y).
8. R. J. Aumann, M. Maschler, [Game theoretic analysis of a bankruptcy problem from the Talmud](https://doi.org/10.1016/0022-0531(85)90102-4), J. Econ. Theory 36, 195 (1985).
9. A. Diekmann, [Volunteer's dilemma](https://doi.org/10.1177/0022002785029004003), J. Confl. Resolut. 29, 605 (1985).
10. J. K. Goeree, C. A. Holt, A. M. Smith, [An experimental examination of the volunteer's dilemma](https://doi.org/10.1016/j.geb.2017.01.002), Games Econ. Behav. 102, 303 (2017).
11. P. Ashcroft, P. M. Altrock, T. Galla, [Fixation in finite populations evolving in fluctuating environments](https://doi.org/10.1098/rsif.2014.0663), J. R. Soc. Interface 11, 20140663 (2014).
12. D. Dingli, F. A. C. C. Chalub, F. C. Santos, S. Van Segbroeck, J. M. Pacheco, [Cancer phenotype as the outcome of an evolutionary game between normal and malignant cells](https://doi.org/10.1038/sj.bjc.6605288), Br. J. Cancer 101, 1130 (2009).
13. A. Kaznatcheev, J. Peacock, D. Basanta, A. Marusyk, J. G. Scott, [Fibroblasts and alectinib switch the evolutionary games played by non-small cell lung cancer](https://doi.org/10.1038/s41559-018-0768-z), Nat. Ecol. Evol. 3, 450 (2019).
14. M. Lanctot et al., [OpenSpiel: a framework for reinforcement learning in games](https://arxiv.org/abs/1908.09453), arXiv:1908.09453 (2019).

## Contributing

Games with data of real people or animals are very welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and the [issues](https://github.com/Alisama20/gametheorykit/issues).

To cite the package, use [CITATION.cff](CITATION.cff).

## Author

**A. S. Amari Rabah**

The code of the package is by A. S. Amari Rabah. The report is by A. S. Amari Rabah and A. Rodríguez Garrido.

Project began as part of the coursework for *Physics of Complex Systems* — Bachelor's Degree in Physics, University of Granada, Spain.

## License

[MIT](LICENSE). It is for the package. The report belongs to its two authors.
