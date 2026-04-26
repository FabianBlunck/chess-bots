"""Random bot implementation.

This bot selects moves randomly without any evaluation, useful as a baseline
for comparing other bot strategies.
"""

import random

from chess_python import Board, Bot, Move


class RandomBot(Bot):
    """Bot that selects moves randomly.

    RandomBot provides a baseline for comparing more sophisticated strategies.
    It selects a random legal move without any evaluation or search, making it
    the simplest possible bot implementation.

    This bot is useful for:
        - Baseline performance comparisons
        - Testing bot infrastructure
        - Sanity checking that other bots perform better than random play
    """

    def choose_move(self, board: Board, legal_moves: list[Move]) -> Move:  # noqa: ARG002
        """Select a random legal move.

        Args:
            board: Current board position (ignored).
            legal_moves: List of legal moves in this position.

        Returns:
            Randomly selected move from legal_moves.
        """
        return random.choice(legal_moves)
