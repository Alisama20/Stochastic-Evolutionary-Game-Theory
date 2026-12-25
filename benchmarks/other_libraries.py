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


def random_tree(random: np.random.Generator, players: int, depth: int) -> gt.Tree:
    """Return a game where each player only remembers their own moves."""

    def node(turn: int, own: tuple[str, ...]) -> gt.Turn | list[float]:
        if turn == depth:
            return list(random.normal(size=players))
        who = turn % players
        moves = {}
        for move in "ab":
            mine = tuple(one + move if k == who else one for k, one in enumerate(own))
            moves[move] = node(turn + 1, mine)
        return gt.Turn(str(who), moves, sees=f"{turn} {own[who]}")

    first = node(0, ("",) * players)
    assert isinstance(first, gt.Turn)
    return gt.Tree(first, [str(k) for k in range(players)])


def as_gambit(tree: gt.Tree) -> tuple[pygambit.Game, dict]:
    """Write a tree without luck for pygambit, and say where each place is."""
    game = pygambit.Game.new_tree(players=list(tree.players))
    places: dict[tuple[str, object], pygambit.gambit.Infoset] = {}
    todo = [(game.root, tree.first)]
    while todo:
        node, one = todo.pop()
        if isinstance(one, gt.Turn):
            if (one.player, one.sees) in places:
                game.append_infoset(node, places[one.player, one.sees])
            else:
                game.append_move(node, one.player, list(one.moves))
                places[one.player, one.sees] = node.infoset
            todo += zip(node.children, one.moves.values(), strict=True)
        else:
            game.set_outcome(
                node, game.add_outcome(f"end {len(game.outcomes)}", [float(x) for x in one])
            )
    return game, places


def in_turns(games: int, random: np.random.Generator) -> None:
    """Give our results for games in turns to pygambit, that says what each move wins."""
    apart, regrets = [], []
    for k in range(games):
        tree = random_tree(random, 2 + k % 2, 4)
        other, places = as_gambit(tree)
        mistakes, exact = gt.quantal_response(tree, 2.0), gt.equilibrium(tree)
        for plan in (mistakes, exact):
            theirs = other.mixed_behavior_profile()
            for (player, sees), place in places.items():
                for action in place.actions:
                    theirs[action] = plan[player, sees][action.label]
            if plan is exact:
                regrets.append(float(theirs.max_regret()))
                continue
            for place in places.values():
                logs = [np.log(theirs[one]) for one in place.actions]
                wins = [theirs.action_value(one) for one in place.actions]
                apart.append(abs(logs[1] - logs[0] - 2.0 * (wins[1] - wins[0])))
    print(f"in turns, {games} games: with mistakes {max(apart):.0e} apart, "
          f"and without them the regret is {max(regrets):.0e}")  # fmt: skip


def main() -> None:
    random = np.random.default_rng(1)
    for size, games in ((2, 200), (3, 200), (5, 50), (7, 20), (9, 2)):
        two_players(size, games, random)
    quantal(30, random)
    in_turns(40, random)


if __name__ == "__main__":
    main()
