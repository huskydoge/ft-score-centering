"""Exact oracles (Layer A): categorical bandits, Gaussian bandits and finite-horizon MDP DP.

Facade over oracles_bandit / oracles_gaussian / oracles_mdp so callers can use one import.
"""

from .oracles_bandit import bandit_suite  # noqa: F401
from .oracles_gaussian import gaussian_suite  # noqa: F401
from .oracles_mdp import mdp_suite  # noqa: F401
