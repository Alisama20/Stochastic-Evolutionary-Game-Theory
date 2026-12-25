"""What 4673 people did in 1208 games that they had never seen, 93 460 decisions.

The games, the choices and the errors of the other models are of Zhu, Peterson, Enke and Griffiths
(2025), and the data are at https://osf.io/xrvaw with the license CC BY 4.0. Each row of the file
has the payoffs in cents, and the part of the people that chose up and left.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import gametheorykit as gt

IMAGES = Path(__file__).parent.parent / "docs" / "images"
BLUE, RED, GRAY = "#2a78d6", "#d1495b", "#b8bcc2"
DECISIONS = 93460
# Mean squared error in games that were not used in the fit, from their table S2.
PUBLISHED = [
    ("At random", 0.0875),
    ("Quantal response equilibrium", 0.0269),
    ("Level 2", 0.0260),
    ("Level 2, risk and beliefs", 0.0182),
    ("The same with neural networks", 0.0096),
    ("Neural network", 0.0073),
]


def read() -> tuple[gt.Choices, np.ndarray]:
    """Return the choices, and the shares of up and left."""
    rows = np.genfromtxt(Path(__file__).with_name("zhu2025.csv"), delimiter=",", skip_header=1)
    games = [gt.Game(row[:4].reshape(2, 2), row[4:8].reshape(2, 2)) for row in rows]
    each = DECISIONS / (2 * len(rows))  # people in each side of a game, on average
    counts = [[(each * one, each * (1 - one)) for one in row[8:]] for row in rows]
    return gt.Choices(games, counts), rows[:, 8:]


def shares(people: gt.People, choices: gt.Choices) -> np.ndarray:
    """Return how often they choose up and left."""
    return np.array([[one[0] for one in people.play(game).strategies] for game in choices.games])


def main() -> None:
    choices, seen = read()
    print(f"{len(choices)} games and {choices.people} decisions")
    found = gt.fit(choices)
    print(found)
    new = gt.cross_validate(choices)
    print(f"in new games: {new}, mean squared error {new.error:.4f}")
    usual = gt.fit(choices, gt.People.level(2, 0.1), ["precision"]).people
    old = gt.cross_validate(choices, usual, ["precision"])
    print(f"the usual level 2 in new games: {old}, mean squared error {old.error:.4f}")
    each = DECISIONS / seen.size
    model = shares(found.people, choices)
    noise = float((model * (1 - model)).mean() / each)
    print(f"a perfect model has an error of {noise:.4f}, because each game has {each:.0f} people")

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", width_ratios=(1, 1, 1.25))
    pairs = ((usual, RED, "The usual model: level 2"), (found.people, BLUE, "Two kinds of people"))
    for ax, (people, color, title) in zip(axes, pairs, strict=False):
        ax.plot([0, 1], [0, 1], color="0.6", lw=1, zorder=3)
        ax.plot(shares(people, choices), seen, ".", color=color, ms=3.5, alpha=0.45, mew=0)
        ax.set(xlabel="model", xlim=(0, 1), ylim=(0, 1), aspect="equal")
        ax.set_title(title, fontsize=10.5)
    axes[0].set_ylabel("people that choose a strategy")
    bars = [*PUBLISHED, ("Two kinds of people, 6 numbers", new.error)]
    names, errors = zip(*bars, strict=True)
    ax = axes[2]
    ax.barh(names, errors, color=[GRAY] * len(PUBLISHED) + [BLUE], height=0.62)
    for k, one in enumerate(errors):
        ax.text(one + 0.001, k, f"{one:.4f}", va="center", fontsize=8.5)
    ax.axvline(noise, color="0.35", lw=1, ls=":")
    ax.text(noise + 0.0012, -0.72, "perfect", fontsize=8, color="0.35", va="center")
    ax.set(xlim=(0, 0.1), ylim=(6.5, -1.1), xlabel="mean squared error in new games")
    ax.tick_params(axis="y", length=0, labelsize=8.5)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "new_games.png", dpi=170)


if __name__ == "__main__":
    main()
