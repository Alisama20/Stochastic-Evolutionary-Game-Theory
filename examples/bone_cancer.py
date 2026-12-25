"""Why a tumour in the bone sometimes grows and sometimes disappears.

Two kinds of cells keep the bone: osteoclasts remove it and osteoblasts build it. The cells of the
multiple myeloma help the first ones and stop the second ones. This is the game of Dingli et al.
(2009), also in Pacheco, Santos and Dingli (2014).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import gametheorykit as gt

IMAGES = Path(__file__).parent.parent / "docs" / "images"
CELLS = ["osteoclasts", "osteoblasts", "myeloma"]
CORNERS = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
HEALTHY, SICK = "#2a78d6", "#d1495b"


def bone(help_: float, harm: float) -> gt.Game:
    """Return the game, with the help to the osteoclasts and the harm to the osteoblasts."""
    return gt.Game.symmetric([[0, 1, help_], [1, 0, -harm], [help_, 0, 0]], CELLS)


def draw(ax: plt.Axes, game: gt.Game, title: str) -> None:
    ax.fill(*CORNERS.T, fc="none", ec="0.6", lw=1)
    each = 8
    for a in range(1, each):
        for b in range(1, each - a):
            start = np.array([a, b, each - a - b]) / each
            shares = gt.replicator(game, start, np.linspace(0, 150, 1500))
            color = SICK if shares[-1, 2] > 0.01 else HEALTHY
            x, y = (shares @ CORNERS).T
            ax.plot(x, y, color=color, lw=0.9, alpha=0.8)
            k = np.searchsorted(np.hypot(x - x[0], y - y[0]), 0.035)
            arrow = {"arrowstyle": "-|>", "color": color, "lw": 0.9}
            if 0 < k < len(x) - 1:
                ax.annotate("", (x[k + 1], y[k + 1]), (x[k], y[k]), arrowprops=arrow)
    for one in gt.rest_points(game):
        ax.plot(*(one.shares @ CORNERS), "o", ms=8, color="k", mfc="k" if one.stable else "w")
    for name, corner, place in zip(CELLS, CORNERS, ("right", "left", "center"), strict=True):
        ax.annotate(name, corner, (0, 9 if place == "center" else -16), ha="center",
                    textcoords="offset points")  # fmt: skip
    ax.set_title(title, fontsize=10.5, pad=18)
    ax.set(aspect="equal", xlim=(-0.12, 1.12), ylim=(-0.12, 0.97))
    ax.axis("off")


def main() -> None:
    cases = {
        "help 0.5, harm 0.2\nthe tumour disappears": (0.5, 0.2),
        "help 0.8, harm 1\nit depends on its size": (0.8, 1.0),
        "help 1.4, harm 1\nthe tumour always grows": (1.4, 1.0),
    }
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), layout="constrained")
    for ax, (title, values) in zip(axes, cases.items(), strict=True):
        game = bone(*values)
        draw(ax, game, title)
        print(title.replace("\n", ": "))
        for one in gt.rest_points(game):
            shares = ", ".join(
                f"{k} {x:.2f}" for k, x in zip(CELLS, one.shares, strict=True) if x > 0
            )
            print(f"  {'stable  ' if one.stable else 'unstable'} {shares}")
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "bone_cancer.png", dpi=170)


if __name__ == "__main__":
    main()
