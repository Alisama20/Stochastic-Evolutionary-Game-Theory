"""The game that lung cancer cells play, from the images of a laboratory.

The cells and the published games are of Kaznatcheev et al. (2019). The script downloads the
sizes of the populations from their repository.
"""

import io
import re
from pathlib import Path
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import theilslopes

import gametheorykit as gt

SOURCE = (
    "https://raw.githubusercontent.com/kaznatcheev/GameAssay/"
    "16796a709229184f4e518c12b6058dfeca268826/Processed/"
)
IMAGE = Path(__file__).parents[1] / "docs" / "images" / "cells.png"
HOURS = 4  # between two images
#: With the drug and with fibroblasts, 1 or 0. The numbers are per 100 images.
PUBLISHED = {
    (0, 0): [[2.5, 2.4], [4.0, 2.7]],
    (0, 1): [[2.6, 3.5], [3.1, 3.0]],
    (1, 0): [[-1.0, -1.3], [4.3, 2.3]],
    (1, 1): [[0.5, -0.4], [3.8, 2.4]],
}
NAMES = {(0, 0): "no drug", (0, 1): "fibroblasts", (1, 0): "drug", (1, 1): "drug and fibroblasts"}


def download(name: str) -> bytes:
    with urlopen(SOURCE + name, timeout=60) as answer:
        return bytes(answer.read())


def layout(text: str, name: str) -> np.ndarray:
    """Read a table of the file with the plan of the plate, without running it."""
    table = text[text.index(f"{name} = ") :]
    rows = re.findall(r"\[([^\[\]]*)\]", table[: table.index("])") + 1])
    return np.array([[float(one.replace("np.NaN", "nan")) for one in row.split(",")]
                     for row in rows])  # fmt: skip


def read() -> dict[str, np.ndarray]:
    """Return the experiment: one place for each well of the plate."""
    text = download("DataLoad.py").decode()
    seeded, drug, fibroblasts = (layout(text, one) for one in ("propP", "drugV", "fibroV"))
    # The channels have the names changed, as the authors say.
    parental, resistant = (
        np.load(io.BytesIO(download(f"{one}_all.npy")), allow_pickle=False)[:30]
        for one in ("green", "red")
    )
    # From the area of each color to the number of cells, with what was put in each well.
    good = ((seeded >= 0.1) & (seeded <= 0.9)) | (seeded == 0) | (seeded == 1)
    cells = []
    for area, guide in ((parental, seeded), (resistant, 1 - seeded)):
        slope, zero = np.polyfit(guide[good], area[0][good], 1)
        cells.append(np.maximum(area[3] - zero, 0) / slope)
    with np.errstate(invalid="ignore"):
        share = np.where((seeded > 0) & (seeded < 1), cells[0] / (cells[0] + cells[1]), seeded)
    keep = good & np.isfinite(share)
    shares = np.stack([share, 1 - share], axis=-1)
    images = np.arange(30)
    growth = np.stack([100 * gt.growth_rate(images, one) for one in (parental, resistant)], axis=-1)
    growth[np.stack([seeded == 0, seeded == 1], axis=-1)] = np.nan
    errors = np.stack([error(images, one) for one in (parental, resistant)], axis=-1)
    return {"keep": keep, "drug": drug, "fibroblasts": fibroblasts, "shares": shares,
            "growth": growth, "errors": errors}  # fmt: skip


def error(images: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Return the error of each growth, as in the article."""
    found = np.full(sizes.shape[1:], np.nan)
    for well in np.ndindex(found.shape):
        there = sizes[(slice(None), *well)] > 0
        if there.sum() > 2:
            logs = np.log(sizes[(slice(None), *well)][there])
            slope, _, low, high = theilslopes(logs, images[there], alpha=0.682)
            found[well] = 100 * max(slope - low, high - slope)
    return found


def as_published(shares: np.ndarray, growth: np.ndarray, errors: np.ndarray) -> np.ndarray:
    """Return the game with the weights of the article."""
    rows = []
    for one in (0, 1):
        there = np.isfinite(growth[:, one])
        slope, zero = np.polyfit(shares[there, 0], growth[there, one], 1, w=1 / errors[there, one])
        rows.append([slope + zero, zero])
    return np.array(rows)


def main() -> None:
    data = read()
    figure, axes = plt.subplots(1, 4, figsize=(12.5, 3.6), sharey=True, layout="constrained")
    colors = {"parental": "#2878d8", "resistant": "#d1495b"}
    line = np.linspace(0, 1, 50)
    equal = 0
    for ax, (case, published) in zip(axes, PUBLISHED.items(), strict=True):
        wells = data["keep"] & (data["drug"] == case[0]) & (data["fibroblasts"] == case[1])
        shares, growth = data["shares"][wells], data["growth"][wells]
        ours = as_published(shares, growth, data["errors"][wells])
        equal += int((np.abs(ours - published) < 0.0501).sum())
        found = gt.measure(shares, growth, list(colors))
        ends = found.outcomes()
        name, chance = max(ends.items(), key=lambda one: one[1])
        print(f"\n{NAMES[case]}, {wells.sum()} wells\n{found}\n{name}: {chance:.1%}")
        for k, (cells, color) in enumerate(colors.items()):
            ax.plot(shares[:, 0], growth[:, k], ".", color=color, ms=5, alpha=0.5, mew=0)
            row = found.game.payoffs[0][k]
            ax.plot(line, row[0] * line + row[1] * (1 - line), color=color, lw=2, label=cells)
        ax.set_title(f"{NAMES[case]}\n{name}: {min(chance, 0.999):.0%}" if chance < 0.995
                     else f"{NAMES[case]}\n{name}: > 99%", fontsize=11)  # fmt: skip
        ax.set_xlabel("share of parental cells")
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0, color="0.8", lw=0.8, zorder=0)
    print(f"\nwith the weights of the article, {equal} of its 16 numbers are the same")
    axes[0].set_ylabel(f"growth in {HOURS} hours (%)")
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    figure.savefig(IMAGE, dpi=150)


if __name__ == "__main__":
    main()
