"""Game theory in Python: rational players, people that make mistakes, and populations."""

from . import classic
from .game import Game, Profile
from .linear import Agreement, correlated, undominated
from .nash import equilibria, equilibrium, pure_equilibria
from .population import Fixation, Population, Trajectory
from .quantal import quantal_response
from .replicator import RestPoint, replicator, rest_points

__all__ = [
    "Agreement",
    "Fixation",
    "Game",
    "Population",
    "Profile",
    "RestPoint",
    "Trajectory",
    "classic",
    "correlated",
    "equilibria",
    "equilibrium",
    "pure_equilibria",
    "quantal_response",
    "replicator",
    "rest_points",
    "undominated",
]
__version__ = "0.1.0"
