"""Material-based bot implementation.

This bot evaluates positions based purely on material balance using standard
piece values (pawn=1, knight=3, bishop=3, rook=5, queen=9).
"""

from chess_python import Board, Colour

from src.bots.base import SimpleBot
from src.utils.evaluation import EvaluationUtils


class MaterialBot(SimpleBot):
    """Bot that evaluates positions based on material balance.

    MaterialBot uses alpha-beta search with a simple material-counting
    evaluation function. It assigns standard piece values and calculates
    the material advantage for white minus black.

    Piece values:
        - Pawn: 1
        - Knight: 3
        - Bishop: 3
        - Rook: 5
        - Queen: 9
        - King: 0 (not counted in material)

    The evaluation is normalized to the range [-100, 100] to maintain
    consistency with other bot implementations.
    """

    def __init__(self, search_depth: int = 3) -> None:
        """Initialize MaterialBot with search depth.

        Args:
            search_depth: Depth to search in plies (default: 3).
        """
        super().__init__(search_depth)

    def evaluate(self, board: Board) -> float:
        """Calculate material balance from current side's perspective.

        Uses EvaluationUtils.calculate_material() to sum piece values,
        then normalizes to [-100, 100] range and adjusts for side to move.

        Args:
            board: Board position to evaluate.

        Returns:
            Evaluation score in range [-100, 100].
            Positive favors white, negative favors black.
            Score is from the current side to move's perspective.
        """
        # Calculate raw material balance (white - black)
        material = EvaluationUtils.calculate_material(board)

        # Normalize to [-100, 100] range
        # Maximum material difference is ~39 (queen + 2 rooks + 2 bishops + 2 knights + 8 pawns)
        # Use 40 as a reasonable maximum for normalization
        max_material = 40.0
        normalized = (material / max_material) * 100.0

        # Clamp to [-100, 100] range as promotions could technically exceed max_material bound
        normalized = max(-100.0, min(100.0, normalized))

        # Return from current side's perspective
        if board.side_to_move == Colour.WHITE:
            return normalized
        else:  # noqa: RET505
            return -normalized
