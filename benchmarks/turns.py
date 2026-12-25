"""Poker, and an experiment where people move in turns, against published results."""

from functools import partial

import numpy as np
from scipy.optimize import minimize_scalar

import gametheorykit as gt

#: McKelvey and Palfrey (1998), with the erratum of 2015: how many people arrived at each turn, and
#: at the end, and what the authors calculated. The erratum says that 0.527 of the people took the
#: money in the fifth turn of six, the same as in the fourth one. But 26 of 97 went on, so it is
#: 0.732, and only with this number the loss is the published one.
CENTIPEDE = {
    4: {
        "people": [281, 261, 161, 57, 14],
        "published": [0.246, 0.315, 0.683, 0.938],
        "precision": 1.70,
        "loss": 424.93,
    },
    6: {
        "people": [281, 279, 261, 205, 97, 26, 4],
        "published": [0.236, 0.252, 0.240, 0.478, 0.842, 0.980],
        "precision": 0.61,
        "loss": 534.03,
    },
}


def leduc() -> gt.Tree:
    """Return a poker with six cards, two rounds and a card on the table."""
    cards = "JJQQKK"

    def play(deal: tuple[int, int], table: str, chips: tuple[int, int], seen: tuple[str, ...],
             raises: int) -> gt.Turn:  # fmt: skip
        round_ = seen[seen.index(table) + 1 :] if table else seen
        me = len(round_) % 2
        behind = chips[1 - me] - chips[me]

        def after(move: str, paid: int) -> gt.Turn | gt.Luck | tuple[int, int]:
            now = (chips[0] + paid, chips[1]) if me == 0 else (chips[0], chips[1] + paid)
            story = (*seen, move)
            if move == "raise" or not round_:
                return play(deal, table, now, story, raises + (move == "raise"))
            if table:
                return show(deal, table, now[0])
            left = [cards[k] for k in range(6) if k not in deal]
            new = {
                f"table {one}": (left.count(one) / 4, play(deal, f"table {one}", now,
                                                           (*story, f"table {one}"), 0))
                for one in sorted(set(left))
            }  # fmt: skip
            return gt.Luck(new)

        moves = {}
        if behind:
            moves["fold"] = (-chips[0], chips[0]) if me == 0 else (chips[1], -chips[1])
        moves["call" if behind else "check"] = after("call" if behind else "check", behind)
        if raises < 2:
            moves["raise"] = after("raise", behind + (4 if table else 2))
        return gt.Turn(["first", "second"][me], moves, sees=(cards[deal[me]], *seen))

    def show(deal: tuple[int, int], table: str, chips: int) -> tuple[int, int]:
        value = [(cards[one] == table[-1], "JQK".index(cards[one])) for one in deal]
        won = chips * ((value[0] > value[1]) - (value[0] < value[1]))
        return won, -won

    deals = [(one, two) for one in range(6) for two in range(6) if one != two]
    return gt.Tree(
        gt.Luck({str(one): (1 / 30, play(one, "", (1, 1), (), 0)) for one in deals}),
        players=["first", "second"],
    )


def poker() -> None:
    for name, game, value in (("Kuhn", gt.classic.poker(), -1 / 18), ("Leduc", leduc(), -0.0856)):
        found = gt.equilibrium(game)
        ends = len(game.luck)
        print(f"poker of {name}, {ends} ends: the first player gets {found.payoffs[0]:.5f}, "
              f"published {value:.4f}. Regret {found.regret:.0e}")  # fmt: skip


def takes(moves: int, precision: float) -> np.ndarray:
    return gt.quantal_response(gt.classic.centipede(moves), precision).chances[::2]


def loss(moves: int, precision: float) -> float:
    """Return how far the model is from the people, as in the article."""
    people, model = np.array(CENTIPEDE[moves]["people"]), takes(moves, precision)
    took = people[:-1] - people[1:]
    return float(-(took * np.log(model) + people[1:] * np.log(1 - model)).sum())


def centipede() -> None:
    for moves, data in CENTIPEDE.items():
        apart = np.abs(takes(moves, data["precision"]) - data["published"]).max()
        best = minimize_scalar(partial(loss, moves), bounds=(0.1, 3), method="bounded").x
        print(f"centipede of {moves} moves: {apart:.4f} apart. Best precision {best:.2f}, "
              f"published {data['precision']:.2f}. Loss {loss(moves, best):.2f}, "
              f"published {data['loss']:.2f}")  # fmt: skip


if __name__ == "__main__":
    poker()
    centipede()
