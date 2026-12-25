"""What 864 people did in twelve games, and the professionals in 1417 penalties.

The games and the choices are of Selten and Chmura (2008), and the values of the theories of
Brunner, Camerer and Goeree (2011), who corrected them. Each game was played 200 times by 12 or 6
groups of 8 people. The penalties are of Palacios-Huerta (2003).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

import gametheorykit as gt

IMAGES = Path(__file__).parent.parent / "docs" / "images"
BLUE, RED = "#2a78d6", "#d1495b"


def read() -> tuple[list[gt.Game], np.ndarray]:
    """Return the games, and the columns of the file."""
    rows = np.genfromtxt(Path(__file__).with_name("selten2008.csv"), delimiter=",", names=True)
    games = []
    for row in rows:
        first = [[row["up_left"], row["up_right"]], [row["down_left"], row["down_right"]]]
        second = [[row["left_up"], row["right_up"]], [row["left_down"], row["right_down"]]]
        names = [["up", "down"], ["left", "right"]]
        games.append(gt.Game(first, second, strategies=names))
    return games, rows


def chances(profiles: list[gt.Profile]) -> np.ndarray:
    """Return how often they play up and left."""
    return np.array([[one[0][0], one[1][0]] for one in profiles])


def penalties() -> None:
    """Compare the equilibrium of a penalty with what the professionals do."""
    goals = [[58.30, 94.97], [92.91, 69.92]]  # in 100 penalties
    found = gt.equilibrium(gt.Game.zero_sum(goals))
    print(f"to the weak side of the kicker: {found[0][0]:.2%} (published 38.54%, real 39.98%)")
    print(f"the goalkeeper goes there: {found[1][0]:.2%} (published 41.99%, real 42.31%)")


def main() -> None:
    penalties()
    games, rows = read()
    people = np.column_stack([rows["up"], rows["left"]])

    def quantal(precision: float) -> np.ndarray:
        return chances([gt.quantal_response(game, precision) for game in games])

    def distance(found: np.ndarray) -> float:
        return float(((found - people) ** 2).sum(axis=1).mean())

    # One number for all the games and players.
    best = minimize_scalar(lambda one: distance(quantal(one)), bounds=(0.1, 5), method="bounded").x
    nash, mistakes = chances([gt.equilibrium(game) for game in games]), quantal(best)
    for name, found, short in (("Nash", nash, "nash"), ("with mistakes", mistakes, "qre")):
        published = np.column_stack([rows[f"{short}_up"], rows[f"{short}_left"]])
        apart = np.abs(found - published).max()
        print(f"{name}: mean squared distance to the people {distance(found):.4f}, "
              f"and at most {apart:.4f} from the published values")  # fmt: skip
    print(f"at random: {distance(np.full_like(people, 0.5)):.4f}")
    print(f"precision {best:.3f}, and the published one is 1.05")

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained", sharey=True)
    titles = ("Nash equilibrium: nobody makes mistakes", "Quantal response: one number for all")
    for ax, found, color, title in zip(axes, (nash, mistakes), (RED, BLUE), titles, strict=True):
        ax.plot([0, 1], [0, 1], color="0.75", lw=1)
        ax.plot(found[:, 0], people[:, 0], "o", color=color, ms=7, label="first player, up")
        ax.plot(found[:, 1], people[:, 1], "s", mfc="none", color=color, ms=7, label="second, left")
        ax.set(xlabel="theory", xlim=(0, 1), ylim=(0, 1), aspect="equal")
        ax.set_title(title, fontsize=10.5)
        ax.legend(frameon=False, loc="upper left")
    axes[0].set_ylabel("864 people")
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "experiments.png", dpi=170)


if __name__ == "__main__":
    main()
