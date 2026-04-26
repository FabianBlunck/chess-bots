"""Search algorithms for chess bots.

This package provides search algorithms used by simple bots,
including alpha-beta pruning for minimax tree traversal.
"""

from .alpha_beta import AlphaBetaSearch

__all__ = ["AlphaBetaSearch"]
