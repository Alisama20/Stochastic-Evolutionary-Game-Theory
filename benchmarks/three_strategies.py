"""The same people in 486 games of three strategies, of Fudenberg and Liang (2019).

It downloads their data from the repository of ElementaryNet (d'Eon, Murad, Leyton-Brown and Wright,
2026), and needs an internet connection.
"""

import tempfile
from pathlib import Path
from urllib.request import urlretrieve

from scipy.io import loadmat

import gametheorykit as gt

SOURCE = (
    "https://raw.githubusercontent.com/gregdeon/elementarynet/"
    "69005d68b367b8cab4a51327ae00061d2c545d90/torch_bgt/data/"
)
NAMES = {
    "ALabData": "students in a laboratory",
    "AMTData": "random games, on the internet",
    "ANewData": "games made to be difficult, on the internet",
}


def read(name: str, folder: Path) -> gt.Choices:
    """Return the games of a file, where only the first player was seen."""
    file = folder / f"{name}.mat"
    urlretrieve(SOURCE + file.name, file)
    data = loadmat(file)
    pairs = zip(data["row"].ravel(), data["column"].ravel(), strict=True)
    games = [gt.Game(first.astype(float), second.astype(float)) for first, second in pairs]
    return gt.Choices(games, [(counts, None) for counts in data["freq"][:, :3]])


def main() -> None:
    usual = gt.People.level(2, 0.05)
    with tempfile.TemporaryDirectory() as folder:
        for name, text in NAMES.items():
            choices = read(name, Path(folder))
            better = gt.cross_validate(choices, usual, ["precision", "belief", "curve"])
            found = gt.fit(choices).people
            print(f"{text}: {len(choices)} games, {choices.people} decisions")
            print(f"  without a new fit             {gt.People().score(choices)}")
            print(f"  fitted, in new games          {gt.cross_validate(choices)}")
            print(f"  level 2 with risk and beliefs {better}")
            print(f"  {found.team:.0%} of them play for the team")


if __name__ == "__main__":
    main()
