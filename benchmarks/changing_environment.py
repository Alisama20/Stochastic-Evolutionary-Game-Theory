"""The curves of Ashcroft, Altrock and Galla (2014), Fig. 3.

The environment jumps between a game of coexistence and one of coordination. The numbers of
``ashcroft2014.csv`` come from the lines of the figure in the PDF.
"""

from pathlib import Path

import numpy as np

import gametheorykit as gt

COEXISTENCE = gt.Game.symmetric([[1, 1.5], [1.9, 1]])
COORDINATION = gt.Game.symmetric([[1, 0.5], [0.1, 1]])


def main() -> None:
    published = np.genfromtxt(
        Path(__file__).with_name("ashcroft2014.csv"), delimiter=",", names=True
    )
    worst = np.zeros(2)
    print("switching   probability (paper, here)   generations (paper, here)")
    for row in published:
        up = row["p_plus"]
        switching = [[1 - up, up], [0.01, 0.99]]
        population = gt.Population(
            [COEXISTENCE, COORDINATION], size=50, selection=0.5, switching=switching
        )
        found = population.fixation(0, among=1)
        for start, name in enumerate(("coexistence", "coordination")):
            chance, time = row[f"probability_{name}"], row[f"time_{name}"]
            apart = [found.probability[start] / chance - 1, found.time[start] / time - 1]
            worst = np.maximum(worst, np.abs(apart))
        print(f"{up:9.2e}   {row['probability_coexistence']:.5f}, {found.probability[0]:.5f}"
              f"            {row['time_coexistence']:6.2f}, {found.time[0]:6.2f}")  # fmt: skip
    print(f"largest difference: {worst[0]:.2%} in the probability, {worst[1]:.2%} in the time")


if __name__ == "__main__":
    main()
