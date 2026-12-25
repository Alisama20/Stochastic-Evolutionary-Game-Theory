"""One mutant in a population whose environment changes.

This is the model of the original work of this project. In one environment the two strategies live
together, and in the other one the most common wins. The points are of Ashcroft, Altrock and Galla
(2014), Fig. 3. In the last plot one strategy wins a lot or a little, by luck, and the other one
always wins 1. The lines are the formula, and the points are the exact populations.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

import gametheorykit as gt

HERE = Path(__file__).parent
IMAGES = HERE.parent / "docs" / "images"
COLORS = {"coexistence": "#2a78d6", "coordination": "#d1495b"}
SIZE, SELECTION = 50, 0.5


def risky(mean: float, spread: float, good: float) -> gt.Population:
    """Return a population where the first strategy wins a lot or a little, by luck.

    The other one always wins 1. ``good`` is the probability of the good environment, and it is
    drawn again in each step.
    """
    high = mean + spread * np.sqrt((1 - good) / good)
    low = mean - spread * np.sqrt(good / (1 - good))
    games = [gt.Game.symmetric([[one, one], [1, 1]]) for one in (high, low)]
    switching = [[good, 1 - good]] * 2
    return gt.Population(games, SIZE, SELECTION, rule="fermi", switching=switching)


def neutral(spread: float, good: float) -> float:
    """Return the mean that a risky strategy needs to be as good as the safe one."""

    def advantage(mean: float) -> float:
        chance = risky(mean, spread, good).fixation(0, among=1).probability
        return float(SIZE * (good * chance[0] + (1 - good) * chance[1]) - 1)

    return float(brentq(advantage, 1 - 2 * spread - 0.1, 1 + 2 * spread + 0.1))


def formula(spread: np.ndarray, good: float) -> np.ndarray:
    """Return the same mean. A step to each side has to be equally likely on average."""
    high = np.exp(SELECTION * spread * np.sqrt((1 - good) / good))
    low = np.exp(-SELECTION * spread * np.sqrt(good / (1 - good)))
    half = (2 * good - 1) * (high - low) / 2
    return 1 - np.log(half + np.sqrt(half**2 + high * low)) / SELECTION


def main() -> None:
    games = [
        gt.Game.symmetric([[1, 1.5], [1.9, 1]]),
        gt.Game.symmetric([[1, 0.5], [0.1, 1]]),
    ]
    rates = np.logspace(-4, 0, 60)
    found = [
        gt.Population(games, SIZE, SELECTION, switching=[[1 - one, one], [0.01, 0.99]]).fixation(
            0, among=1
        )
        for one in rates
    ]
    chances = np.array([one.probability for one in found])
    times = np.array([one.time for one in found])
    file = HERE.parent / "benchmarks" / "ashcroft2014.csv"
    paper = np.genfromtxt(file, delimiter=",", names=True)

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    for start, (name, color) in enumerate(COLORS.items()):
        for ax, lines, column in ((axes[0], chances, "probability"), (axes[1], times, "time")):
            ax.semilogx(rates, lines[:, start], color=color, label=f"begins in {name}")
            ax.plot(paper["p_plus"], paper[f"{column}_{name}"], "o", mfc="none", color=color, ms=4)
    axes[0].set(ylabel="probability that the mutant wins", ylim=(0, 0.04))
    axes[1].set(ylabel="generations until it wins", ylim=(0, None))
    axes[0].legend(frameon=False, loc="upper left")
    for ax in axes[:2]:
        ax.set_xlabel("probability of leaving coexistence, each step")

    spreads = np.linspace(0, 5, 11)
    shades = {0.25: "#2a78d6", 0.5: "0.45", 0.75: "#e8a33d"}
    line = np.linspace(0, 5, 200)
    for good, color in shades.items():
        means = np.array([neutral(one, good) for one in spreads])
        apart = np.abs(means - formula(spreads, good)).max()
        print(f"good {good:.0%} of the time: a spread of 5 needs a mean of {means[-1]:.3f}, "
              f"and the formula is {apart:.0e} apart")  # fmt: skip
        axes[2].plot(line, formula(line, good), color=color)
        axes[2].plot(spreads, means, "o", mfc="none", color=color, ms=4, clip_on=False)
        axes[2].annotate(f"good {good:.0%}\nof the time", (5.2, means[-1]), color=color,
                         va="center", fontsize=9, annotation_clip=False)  # fmt: skip
    axes[2].set(xlabel="spread of the payoff", ylabel="mean payoff to be as good as a safe 1")
    axes[2].set(xlim=(0, 5))
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "changing_environment.png", dpi=170)


if __name__ == "__main__":
    main()
