"""Game theory in Python: rational players, real people, groups that share, and evolution."""

from . import classic
from .coalitions import Coalitions, voting_power
from .game import Game, Profile
from .incentives import Incentives, incentives
from .linear import Agreement, correlated, undominated
from .measure import Measured, growth_rate, measure
from .nash import equilibria, equilibrium, pure_equilibria
from .people import Choices, Fit, People, Score, cross_validate, fit
from .population import Fixation, Population, Trajectory
from .quantal import quantal_response
from .replicator import RestPoint, replicator, rest_points
from .tree import Luck, Plan, Tree, Turn

__all__ = [
    "Agreement",
    "Choices",
    "Coalitions",
    "Fit",
    "Fixation",
    "Game",
    "Incentives",
    "Luck",
    "Measured",
    "People",
    "Plan",
    "Population",
    "Profile",
    "RestPoint",
    "Score",
    "Trajectory",
    "Tree",
    "Turn",
    "classic",
    "correlated",
    "cross_validate",
    "equilibria",
    "equilibrium",
    "fit",
    "growth_rate",
    "incentives",
    "measure",
    "pure_equilibria",
    "quantal_response",
    "replicator",
    "rest_points",
    "undominated",
    "voting_power",
]
__version__ = "0.3.0"
