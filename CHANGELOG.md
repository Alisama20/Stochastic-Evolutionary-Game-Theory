# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [0.3.0] - 2026-12-25

- `Tree` has games where the players move in turns, with `Turn` and `Luck`. A player may not see everything. `equilibrium` and `quantal_response` work with them, and `Tree.game` writes them as a table.
- `measure` finds the game that cells or other populations play, from how fast they grow, with errors and the probability of each end. `growth_rate` is the step before.
- `Coalitions` shares what a group wins or pays, with the value of Shapley or the nucleolus, and says who wants to leave. `voting_power` is for votes.
- `classic` has an ultimatum, the centipede and the poker of Kuhn.
- New comparisons with OpenSpiel, with an experiment in turns and with cells of lung cancer.

## [0.2.0] - 2026-12-25

- `People` says what people do in a game that they have never seen. It has 6 numbers, from 93 460 decisions in 1208 games, and its error is similar to the one of a neural network.
- `fit` finds the numbers in the choices of your own experiment, with their errors. `Choices` has the data, and `cross_validate` tests the model in games that were not used.
- `incentives` finds the cheapest promise that makes people choose something.
- Two new comparisons, with 1208 games of two strategies and 486 games of three.

## [0.1.0] - 2026-12-25

First version of the package.

- `Game` has a game of any number of players, with names. `classic` has the best known ones.
- `equilibria` finds all the equilibria of two players, `equilibrium` one of any game, and `pure_equilibria` the ones without luck.
- `quantal_response` finds what players do when they make mistakes.
- `correlated` finds the best agreement that everyone wants to keep, and `undominated` removes the strategies that are never a good idea.
- `replicator` and `rest_points` follow very large populations.
- `Population` has finite ones, also when the game changes with time: `fixation`, `stationary` and `long_run` are exact, and `simulate` follows some of them.
- Comparisons with other libraries, with experiments with people and with published curves.
- The original script stopped each population after 1000 steps, and lost from 68 to 96 % of the times that the mutant wins. The new results are exact.

[0.3.0]: https://github.com/Alisama20/gametheorykit/releases/tag/v0.3.0
[0.2.0]: https://github.com/Alisama20/gametheorykit/releases/tag/v0.2.0
[0.1.0]: https://github.com/Alisama20/gametheorykit/releases/tag/v0.1.0
