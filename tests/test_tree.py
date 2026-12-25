"""Games in turns."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from gametheorykit import Luck, Plan, Tree, Turn, classic, equilibrium, quantal_response
from gametheorykit.tree import gains


def random_tree(seed: int, players: int, depth: int, *, hide: bool) -> Tree:
    """Return a game where each player remembers only their own moves, or sees everything."""
    random = np.random.default_rng(seed)

    def node(turn: int, own: tuple, story: tuple):  # type: ignore[no-untyped-def,type-arg]
        if turn == depth:
            return tuple(random.integers(-9, 10, players))
        if random.random() < 0.15:
            one = random.random()
            return Luck({"a": (one, node(turn + 1, own, (*story, "a"))),
                         "b": (1 - one, node(turn + 1, own, (*story, "b")))})  # fmt: skip
        who = turn % players
        after = {}
        for move in "ab":
            mine = tuple((*x, turn, move) if k == who else x for k, x in enumerate(own))
            after[move] = node(turn + 1, mine, (*story, move))
        return Turn(str(who), after, sees=(turn, own[who]) if hide else None)

    names = [str(k) for k in range(players)]
    return Tree(node(0, ((),) * players, ()), names)


def as_table(plan: Plan) -> float:
    """Return the regret of a plan in the table of the game, that uses other code."""
    tree = plan.tree
    each = [
        [np.prod([plan.chances[k] for k in one]) for one in tree._plans(who)]
        for who in range(len(tree.players))
    ]
    np.testing.assert_allclose(tree.game().payoff(*each), plan.payoffs, atol=1e-9)
    return tree.game().regret(*each)


@pytest.mark.parametrize("hide", [True, False])
def test_nobody_wins_by_changing(hide: bool) -> None:
    for seed, (players, depth) in enumerate(product([2, 3], [3, 4])):
        plan = equilibrium(random_tree(seed, players, depth, hide=hide))
        assert plan.regret < 1e-9
        assert as_table(plan) < 1e-9


def test_the_regret_is_the_one_of_the_table() -> None:
    tree = random_tree(5, 3, 4, hide=True)
    random = np.random.default_rng(0).random(tree.moves)
    plan = Plan(tree, (random.reshape(-1, 2) / random.reshape(-1, 2).sum(axis=1)[:, None]).ravel())
    assert as_table(plan) == pytest.approx(plan.regret)


def test_the_slope() -> None:
    tree = random_tree(3, 2, 4, hide=True)
    logs = np.log(np.random.default_rng(1).dirichlet([1, 1], len(tree.places)).ravel())
    _, slope = gains(tree, logs)
    for k, step in enumerate(1e-6 * np.eye(tree.moves)):
        near = (gains(tree, logs + step)[0] - gains(tree, logs - step)[0]) / 2e-6
        np.testing.assert_allclose(near, slope[:, k], atol=1e-7)


def test_the_mistakes_are_in_each_turn() -> None:
    """The last player of the centipede compares two numbers, and the one before knows it."""
    plan = quantal_response(classic.centipede(2, large=4, small=1), 0.3)
    last = 1 / (1 + np.exp(0.3 * (4 - 8)))
    first = 1 / (1 + np.exp(0.3 * (last * 2 + (1 - last) * 16 - 4)))
    assert plan["second", "pass"]["take"] == pytest.approx(last)
    assert plan["first"]["take"] == pytest.approx(first)


def test_poker() -> None:
    plan = equilibrium(classic.poker())
    assert plan.payoffs[0] == pytest.approx(-1 / 18)
    assert plan.regret < 1e-12
    # The second player bluffs with the worst card one of three times, and calls as often.
    assert plan["second", "jack, check"]["bet"] == pytest.approx(1 / 3)
    assert plan["second", "queen, bet"]["call"] == pytest.approx(1 / 3)
    assert equilibrium(classic.poker().game()).payoffs[0] == pytest.approx(-1 / 18)


def test_no_empty_threats() -> None:
    """Selten's horse: the third player does not know who gave them the turn."""
    third = {"left": (3, 3, 2), "right": (0, 0, 0)}, {"left": (4, 4, 0), "right": (0, 0, 1)}
    second = Turn("second", {"down": Turn("third", third[1], sees="a turn"), "across": (1, 1, 1)})
    first = Turn("first", {"down": Turn("third", third[0], sees="a turn"), "across": second})
    plan = equilibrium(Tree(first, players=["first", "second", "third"]))
    # Down and left is also an equilibrium of Nash, but the second player would not keep it.
    assert plan["first"]["across"] == pytest.approx(1)
    assert plan["second", "across"]["across"] == pytest.approx(1)
    assert plan["third", "a turn"]["right"] > 0.5


def test_the_ultimatum() -> None:
    plan = equilibrium(classic.ultimatum(10))
    assert plan["proposer"]["offer 0"] == 1  # zero is as good as nothing for the other one
    assert plan["responder", "offer 1"] == {"yes": 1.0, "no": 0.0}
    assert "responder, after offer 3: yes 1" in str(plan)
    assert plan.reached.sum() == pytest.approx(1)
    with pytest.raises(KeyError):
        plan["nobody"]


def test_the_centipede() -> None:
    assert equilibrium(classic.centipede(6)).payoffs == pytest.approx([0.4, 0.1])
    assert quantal_response(classic.centipede(), 0).chances == pytest.approx(0.5)


def test_luck() -> None:
    game = Tree(Luck({"sun": (0.7, Turn("Ana", {"go": (10,), "stay": (3,)})),
                      "rain": (0.3, Turn("Ana", {"go": (-5,), "stay": (3,)})),
                      "never": (0, Turn("Leo", {}))}))  # fmt: skip
    assert equilibrium(game).payoffs == pytest.approx([0.7 * 10 + 0.3 * 3])


def test_what_is_not_a_game() -> None:
    end = (1, 2)
    with pytest.raises(ValueError, match="without moves"):
        Tree(Turn("Ana", {}))
    with pytest.raises(ValueError, match="add to 1"):
        Tree(Luck({"a": (0.5, end)}))
    with pytest.raises(ValueError, match="2 players"):
        Tree(Turn("Ana", {"a": (1,), "b": end}), players=["Ana", "Leo"])
    with pytest.raises(ValueError, match="not one of the players"):
        Tree(Turn("Eva", {"a": end}), players=["Ana", "Leo"])
    with pytest.raises(ValueError, match="different moves"):
        Tree(Turn("Ana", {k: Turn("Leo", {k: end}, sees=0) for k in "xy"}))
    with pytest.raises(ValueError, match="do not forget"):
        Tree(Turn("Ana", {k: Turn("Ana", {"x": (1,)}, sees=0) for k in "ab"}))
    with pytest.raises(ValueError, match="finite"):
        Tree(Turn("Ana", {"a": (np.nan,)}))
    with pytest.raises(ValueError, match="too large"):
        classic.poker().game(limit=100)
    for wrong in (lambda: classic.ultimatum(5, 0), lambda: classic.centipede(0)):
        with pytest.raises(ValueError, match="has to be"):
            wrong()
