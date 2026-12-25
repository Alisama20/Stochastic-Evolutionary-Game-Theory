"""Three ways to pay so that people go together for the stag.

A stag is worth 40 cents for each hunter, but it needs both. A hare is 30 cents for sure.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import gametheorykit as gt

IMAGES = Path(__file__).parent.parent / "docs" / "images"
HUNT = gt.Game.symmetric([[40, 0], [30, 30]], ["stag", "hare"])
# What a hunter that goes for the stag receives, if the other one goes too and if not.
WAYS = {
    "always": ((1, 1), "#b8bcc2"),
    "only if both go: a prize": ((1, 0), "#d1495b"),
    "only to who goes alone: an insurance": ((0, 1), "#2a78d6"),
}


def main() -> None:
    people = gt.People()
    print(f"without payments {people.play(HUNT)[0][0]:.0%} go for the stag")
    found = gt.incentives(HUNT, ["stag", "stag"], chance=0.8)
    print(f"cheapest promise for 80%:\n{found.payments[0].round(1)}")
    print(f"it costs {found.cost:.1f} cents, and {found.profile[0][0]:.0%} go for the stag")

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.6, 4), layout="constrained")
    for name, (when, color) in WAYS.items():
        points = []
        for cents in np.linspace(0, 40, 161):
            own = np.array([[when[0] * cents, when[1] * cents], [0, 0]])
            game = gt.Game(HUNT.payoffs[0] + own, HUNT.payoffs[1] + own.T)
            first, second = people.play(game).strategies
            points.append((first @ own @ second + first @ own.T @ second, first[0]))
        cost, chance = np.transpose(points)
        ax.plot(cost, chance, color=color, lw=2, label=name)
        enough = chance >= 0.8
        print(f"{name}: {cost[enough].min() if enough.any() else np.nan:.1f} cents for 80%")
    ax.plot(found.cost, found.profile[0][0], "o", color="#2a78d6", ms=7)
    ax.annotate("30 cents to who goes alone", (found.cost, found.profile[0][0]), (13, 0.86),
                fontsize=9, arrowprops={"arrowstyle": "-", "color": "0.5"})  # fmt: skip
    ax.set(xlabel="mean cost of each hunt (cents)", ylabel="people that go for the stag")
    ax.set(xlim=(0, 60), ylim=(0.2, 1))
    ax.legend(frameon=False, loc="lower right", title="who is paid", fontsize=9)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "insurance.png", dpi=170)


if __name__ == "__main__":
    main()
