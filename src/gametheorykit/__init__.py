"""Game theory in Python: rational players, people that make mistakes, and populations."""

from . import classic
from .game import Game, Profile
from .incentives import Incentives, incentives
from .linear import Agreement, correlated, undominated
from .nash import equilibria, equilibrium, pure_equilibria
from .people import Choices, Fit, People, Score, cross_validate, fit
from .population import Fixation, Population, Trajectory
from .quantal import quantal_response
from .replicator import RestPoint, replicator, rest_points

__all__ = [
    "Agreement",
    "Choices",
    "Fit",
    "Fixation",
    "Game",
    "Incentives",
    "People",
    "Population",
    "Profile",
    "RestPoint",
    "Score",
    "Trajectory",
    "classic",
    "correlated",
    "cross_validate",
    "equilibria",
    "equilibrium",
    "fit",
    "incentives",
    "pure_equilibria",
    "quantal_response",
    "replicator",
    "rest_points",
    "undominated",
]
__version__ = "0.2.0"
