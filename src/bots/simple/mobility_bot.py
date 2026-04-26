"""Mobility-based bot implementation.

This bot combines material evaluation with mobility (number of legal moves)
to favor positions with more tactical options and piece activity.
"""

from chess_python import Board, Colour, MoveGen

from src.bots.base import SimpleBot
from src.utils.evaluation import EvaluationUtils


class MobilityBot(SimpleBot):
    """Bot that values piece mobility.

    MobilityBot extends material evaluation by incorporating mobility bonuses
    based on the number of legal moves available. Higher mobility indicates
    more tactical options, better piece coordination, and greater control.

    Special handling:
        - Checkmate: Returns +/-100 (terminal evaluation)
        - Stalemate: Returns 0 (draw)
    """

    def __init__(self, search_depth: int = 3) -> None:
        """Initialize MobilityBot with search depth.

        Args:
            search_depth: Depth to search in plies (default: 3).
        """
        super().__init__(search_depth)

    def evaluate(self, board: Board) -> float:
        """Calculate material + mobility evaluation.

        Combines material balance with mobility bonuses for both sides.
        Mobility is weighted to reward positions with more legal moves.

        Args:
            board: Board position to evaluate.

        Returns:
            Evaluation score in range [-100, 100].
            Positive favors white, negative favors black.
            Score is from the current side to move's perspective.

        Note:
            Returns checkmate (±100) or stalemate (0) scores for terminal
            positions where the side to move has no legal moves.
        """
        # Check for terminal positions (no legal moves)
        legal_moves = MoveGen.legal_moves(board)
        if not legal_moves:
            # No legal moves: checkmate or stalemate
            if board.in_check(board.side_to_move):
                # Checkmate: side to move loses
                return -100.0
            else:  # noqa: RET505
                # Stalemate: draw  # noqa: ERA001
                return 0.0

        # Start with material evaluation
        material = EvaluationUtils.calculate_material(board)

        # Count mobility for both sides
        white_mobility = EvaluationUtils.count_mobility(board, Colour.WHITE)
        black_mobility = EvaluationUtils.count_mobility(board, Colour.BLACK)

        # Calculate mobility advantage
        mobility_diff = white_mobility - black_mobility

        # Combine material and mobility
        # Weight: 85% material, 15% mobility
        # Normalize mobility to similar scale as material (divide by 10)
        total = material + (mobility_diff / 10.0) * 0.15 * 40.0

        # Normalize to [-100, 100] range
        # Maximum combined score is ~46 (40 material + 6 mobility)
        max_score = 50.0
        normalized = (total / max_score) * 100.0

        # Clamp to [-100, 100] range
        normalized = max(-100.0, min(100.0, normalized))

        # Return from current side's perspective
        if board.side_to_move == Colour.WHITE:
            return normalized
        else:  # noqa: RET505
            return -normalized
