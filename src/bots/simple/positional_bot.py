"""Positional bot implementation.

This bot combines material evaluation with piece-square tables to assess
positional factors like piece placement, centralization, and development.
"""

from chess_python import Board, Colour
from chess_python.core.bitboard import pop_lsb

from src.bots.base import SimpleBot
from src.utils.evaluation import EvaluationUtils


class PositionalBot(SimpleBot):
    """Bot that evaluates material and piece positioning.

    PositionalBot extends material evaluation by incorporating piece-square
    tables (PST) that reward good piece placement. The PST values vary by
    game phase (opening, middlegame, endgame) to reflect changing strategic
    priorities.

    Game phases:
        - Opening: Total material > 60 (development and control)
        - Middlegame: Total material 30-60 (tactics and king safety)
        - Endgame: Total material <= 30 (king activity and pawn promotion)
    """

    def __init__(self, search_depth: int = 5, time_limit_ms: int = 2000) -> None:
        """Initialize PositionalBot with search depth and time limit.

        Args:
            search_depth: Maximum depth to search in plies (default: 5).
            time_limit_ms: Time budget per move in milliseconds (default: 2000ms).
        """
        super().__init__(search_depth, time_limit_ms)

    def evaluate(self, board: Board) -> float:
        """Calculate material + positional evaluation.

        Combines material balance with piece-square table bonuses based on
        the current game phase. PST values reward centralization in the
        opening/middlegame and king activity in the endgame.

        Args:
            board: Board position to evaluate.

        Returns:
            Evaluation score in range [-100, 100].
            Positive favors white, negative favors black.
            Score is from the current side to move's perspective.
        """
        # Start with material evaluation
        material = EvaluationUtils.calculate_material(board)

        # Detect game phase and select appropriate PST
        phase = EvaluationUtils.detect_game_phase(board)
        if phase == "opening":
            pst = EvaluationUtils.PST_OPENING
        elif phase == "middlegame":
            pst = EvaluationUtils.PST_MIDDLEGAME
        else:  # endgame
            pst = EvaluationUtils.PST_ENDGAME

        # Calculate positional bonuses from piece-square tables
        positional = 0.0

        for piece_type in range(6):  # PAWN through KING
            # White pieces
            white_pieces = board.pieces(Colour.WHITE, piece_type)
            while white_pieces:
                square, white_pieces = pop_lsb(white_pieces)
                positional += pst[piece_type][square]

            # Black pieces (flip square for black's perspective)
            black_pieces = board.pieces(Colour.BLACK, piece_type)
            while black_pieces:
                square, black_pieces = pop_lsb(black_pieces)
                # Flip square vertically for black (rank 0 <-> rank 7)
                flipped_square = square ^ 56  # XOR with 56 flips ranks
                positional -= pst[piece_type][flipped_square]

        # Combine material and positional scores
        # Weight: 80% material, 20% positional
        total = material + (positional * 0.2)

        # Normalize to [-100, 100] range
        # Maximum combined score is ~48 (40 material + 8 positional)
        max_score = 50.0
        normalized = (total / max_score) * 100.0

        # Clamp to [-100, 100] range
        normalized = max(-100.0, min(100.0, normalized))

        # Return from current side's perspective
        if board.side_to_move == Colour.WHITE:
            return normalized

        return -normalized
