"""The more people see an accident, the more likely it is that nobody helps.

Each one prefers that someone calls, but calling has a cost: the volunteer's dilemma of Diekmann
(1985). In the equilibrium each one waits with the probability ``(cost / benefit)^(1 / (n - 1))``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import gametheorykit as gt

IMAGES = Path(__file__).parent.parent / "docs" / "images"
BLUE, RED, GRAY = "#2a78d6", "#d1495b", "0.45"
BENEFIT, COST = 1.0, 0.2


def main() -> None:
    crowds = np.arange(3, 10)
    helps, nobody, mistakes = [], [], []
    for players in crowds:
        game = gt.classic.volunteer(int(players), BENEFIT, COST)
        found = gt.equilibrium(game)
        helps.append(found[0][0])
        nobody.append(np.prod([one[1] for one in found.strategies]))
        people = gt.quantal_response(game, precision=10)
        mistakes.append(np.prod([one[1] for one in people.strategies]))
    exact = (COST / BENEFIT) ** (crowds / (crowds - 1))
    print("people  each one helps  nobody helps  exact   with mistakes")
    for row in zip(crowds, helps, nobody, exact, mistakes, strict=True):
        print("{:4d}  {:12.3f}  {:12.4f}  {:9.4f}  {:9.4f}".format(*row))

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    left.plot(crowds, helps, "o-", color=BLUE)
    left.set(xlabel="people who see it", ylabel="probability that you help", ylim=(0, 0.6))
    line = np.linspace(3, 9, 200)
    right.plot(line, (COST / BENEFIT) ** (line / (line - 1)), color=GRAY, lw=1, label="formula")
    right.plot(crowds, nobody, "o", color=RED, label="nobody makes mistakes")
    right.plot(crowds, mistakes, "s", mfc="none", color=BLUE, label="with some mistakes")
    right.set(xlabel="people who see it", ylabel="probability that nobody helps", ylim=(0, 0.2))
    right.legend(frameon=False, loc="lower left")
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "bystanders.png", dpi=170)


if __name__ == "__main__":
    main()
