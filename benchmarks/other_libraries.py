"""The equilibria of random games with this package, with nashpy and with pygambit."""

import time

import nashpy
import numpy as np
import pygambit

import gametheorykit as gt


def gambit(game: gt.Game) -> pygambit.Game:
    return pygambit.Game.from_arrays(*game.payoffs)


def points(found: list) -> set[tuple[float, ...]]:
    """Return the equilibria as rounded numbers, to compare them."""
    return {tuple(np.round(np.concatenate(one), 6) + 0.0) for one in found}


def profile(found: pygambit.gambit.MixedStrategyProfile) -> list[np.ndarray]:
    players = found.game.players
    return [np.array([float(found[one]) for one in player.strategies]) for player in players]


def two_players(size: int, games: int, random: np.random.Generator) -> None:
    """Find all the equilibria, with the same games for everyone."""
    equal = {"nashpy": 0, "pygambit": 0}
    seconds = {"here": 0.0, "nashpy": 0.0, "pygambit": 0.0}
    for _ in range(games):
        game = gt.Game(*random.normal(size=(2, size, size)))
        start = time.perf_counter()
        ours = points([one.strategies for one in gt.equilibria(game)])
        seconds["here"] += time.perf_counter() - start

        start = time.perf_counter()
        # With support_enumeration some equilibria are lost, because of the rounding.
        theirs = points(list(nashpy.Game(*game.payoffs).vertex_enumeration()))
        seconds["nashpy"] += time.perf_counter() - start
        equal["nashpy"] += ours == theirs

        other = gambit(game)
        start = time.perf_counter()
        found = pygambit.nash.enummixed_solve(other, rational=False).equilibria
        seconds["pygambit"] += time.perf_counter() - start
        equal["pygambit"] += ours == points([profile(one) for one in found])
    each = ", ".join(f"{name} {1000 * one / games:.1f} ms" for name, one in seconds.items())
    print(f"{size} x {size}, {games} games: the same as nashpy in {equal['nashpy']} "
          f"and as pygambit in {equal['pygambit']}. {each}")  # fmt: skip


def quantal(games: int, random: np.random.Generator) -> None:
    """Compare the quantal response with three players."""
    apart = []
    for _ in range(games):
        game = gt.Game(*random.normal(size=(3, 2, 3, 2)))
        ours = np.concatenate(gt.quantal_response(game, 2.0).strategies)
        found = pygambit.qre.logit_solve_lambda(gambit(game), lam=2.0)[0].profile
        apart.append(np.abs(ours - np.concatenate(profile(found))).max())
    print(f"quantal response, {games} games of three players: {max(apart):.0e} apart")


def main() -> None:
    random = np.random.default_rng(1)
    for size, games in ((2, 200), (3, 200), (5, 50), (7, 20), (9, 2)):
        two_players(size, games, random)
    quantal(30, random)


if __name__ == "__main__":
    main()
