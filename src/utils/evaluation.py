"""Evaluation utilities for chess position assessment.

Provides reusable components for position evaluation including material
calculation, mobility counting, game phase detection, and piece-square tables.
"""

from chess_python import Board, Colour, MoveGen
from chess_python.core.bitboard import popcount
from chess_python.core.board import PieceType


class EvaluationUtils:
    """Utility functions for position evaluation.

    Provides common evaluation components used by multiple bots including
    material calculation, mobility counting, game phase detection, and
    piece-square tables for positional evaluation.
    """

    # Standard piece values (centipawns)
    PIECE_VALUES = {
        PieceType.PAWN: 1,
        PieceType.KNIGHT: 3,
        PieceType.BISHOP: 3,
        PieceType.ROOK: 5,
        PieceType.QUEEN: 9,
        PieceType.KING: 0,
    }

    # Piece-square tables (indexed by square 0-63, LSB=a1, MSB=h8)
    # Values from white's perspective (positive = good for white)
    # fmt: off
    PST_OPENING = {
        PieceType.PAWN: [
            0,  0,  0,  0,  0,  0,  0,  0,   5,  5,  5,  5,  5,  5,  5,  5,
            1,  1,  2,  3,  3,  2,  1,  1,   0,  0,  1,  2,  2,  1,  0,  0,
            0,  0,  0,  2,  2,  0,  0,  0,   0,  0, -1,  0,  0, -1,  0,  0,
            0,  0,  0, -2, -2,  0,  0,  0,   0,  0,  0,  0,  0,  0,  0,  0,
        ],
        PieceType.KNIGHT: [
            -5, -4, -3, -3, -3, -3, -4, -5,  -4, -2,  0,  0,  0,  0, -2, -4,
            -3,  0,  1,  1,  1,  1,  0, -3,  -3,  0,  1,  2,  2,  1,  0, -3,
            -3,  0,  1,  2,  2,  1,  0, -3,  -3,  0,  1,  1,  1,  1,  0, -3,
            -4, -2,  0,  0,  0,  0, -2, -4,  -5, -4, -3, -3, -3, -3, -4, -5,
        ],
        PieceType.BISHOP: [
            -2, -1, -1, -1, -1, -1, -1, -2,  -1,  0,  0,  0,  0,  0,  0, -1,
            -1,  0,  1,  1,  1,  1,  0, -1,  -1,  0,  1,  2,  2,  1,  0, -1,
            -1,  0,  1,  2,  2,  1,  0, -1,  -1,  1,  1,  1,  1,  1,  1, -1,
            -1,  0,  0,  0,  0,  0,  0, -1,  -2, -1, -1, -1, -1, -1, -1, -2,
        ],
        PieceType.ROOK: [
            0,  0,  0,  0,  0,  0,  0,  0,   1,  1,  1,  1,  1,  1,  1,  1,
            0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,  0,  0,  0,  0,
            0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,  0,  0,  0,  0,
            0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  1,  1,  0,  0,  0,
        ],
        PieceType.QUEEN: [
            -2, -1, -1,  0,  0, -1, -1, -2,  -1,  0,  0,  0,  0,  0,  0, -1,
            -1,  0,  1,  1,  1,  1,  0, -1,   0,  0,  1,  1,  1,  1,  0,  0,
             0,  0,  1,  1,  1,  1,  0,  0,  -1,  0,  1,  1,  1,  1,  0, -1,
            -1,  0,  0,  0,  0,  0,  0, -1,  -2, -1, -1,  0,  0, -1, -1, -2,
        ],
        PieceType.KING: [
            -3, -4, -4, -5, -5, -4, -4, -3,  -3, -4, -4, -5, -5, -4, -4, -3,
            -3, -4, -4, -5, -5, -4, -4, -3,  -3, -4, -4, -5, -5, -4, -4, -3,
            -2, -3, -3, -4, -4, -3, -3, -2,  -1, -2, -2, -2, -2, -2, -2, -1,
             2,  2,  0,  0,  0,  0,  2,  2,   2,  3,  1,  0,  0,  1,  3,  2,
        ],
    }

    PST_MIDDLEGAME = {
        PieceType.PAWN: [
            0,  0,  0,  0,  0,  0,  0,  0,   5,  5,  5,  5,  5,  5,  5,  5,
            1,  1,  2,  3,  3,  2,  1,  1,   0,  0,  1,  3,  3,  1,  0,  0,
            0,  0,  0,  3,  3,  0,  0,  0,   1,  1,  0,  0,  0,  0,  1,  1,
            1,  1,  1, -2, -2,  1,  1,  1,   0,  0,  0,  0,  0,  0,  0,  0,
        ],
        PieceType.KNIGHT: [
            -5, -4, -3, -3, -3, -3, -4, -5,  -4, -2,  0,  1,  1,  0, -2, -4,
            -3,  1,  2,  2,  2,  2,  1, -3,  -3,  1,  2,  3,  3,  2,  1, -3,
            -3,  1,  2,  3,  3,  2,  1, -3,  -3,  1,  2,  2,  2,  2,  1, -3,
            -4, -2,  0,  1,  1,  0, -2, -4,  -5, -4, -3, -3, -3, -3, -4, -5,
        ],
        PieceType.BISHOP: [
            -2, -1, -1, -1, -1, -1, -1, -2,  -1,  1,  0,  0,  0,  0,  1, -1,
            -1,  1,  1,  1,  1,  1,  1, -1,  -1,  0,  1,  2,  2,  1,  0, -1,
            -1,  0,  1,  2,  2,  1,  0, -1,  -1,  1,  1,  1,  1,  1,  1, -1,
            -1,  1,  0,  0,  0,  0,  1, -1,  -2, -1, -1, -1, -1, -1, -1, -2,
        ],
        PieceType.ROOK: [
            0,  0,  0,  1,  1,  0,  0,  0,   0,  0,  0,  0,  0,  0,  0,  0,
            0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,  0,  0,  0,  0,
            0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,  0,  0,  0,  0,
            1,  1,  1,  1,  1,  1,  1,  1,   0,  0,  0,  1,  1,  0,  0,  0,
        ],
        PieceType.QUEEN: [
            -2, -1, -1,  0,  0, -1, -1, -2,  -1,  0,  1,  1,  1,  1,  0, -1,
            -1,  1,  1,  1,  1,  1,  1, -1,   0,  1,  1,  2,  2,  1,  1,  0,
             0,  1,  1,  2,  2,  1,  1,  0,  -1,  1,  1,  1,  1,  1,  1, -1,
            -1,  0,  1,  1,  1,  1,  0, -1,  -2, -1, -1,  0,  0, -1, -1, -2,
        ],
        PieceType.KING: [
            -3, -4, -4, -5, -5, -4, -4, -3,  -3, -4, -4, -5, -5, -4, -4, -3,
            -3, -4, -4, -5, -5, -4, -4, -3,  -3, -4, -4, -5, -5, -4, -4, -3,
            -2, -3, -3, -4, -4, -3, -3, -2,  -1, -2, -2, -2, -2, -2, -2, -1,
             2,  2,  0,  0,  0,  0,  2,  2,   2,  3,  1,  0,  0,  1,  3,  2,
        ],
    }

    PST_ENDGAME = {
        PieceType.PAWN: [
            0,  0,  0,  0,  0,  0,  0,  0,   8,  8,  8,  8,  8,  8,  8,  8,
            6,  6,  6,  6,  6,  6,  6,  6,   4,  4,  4,  4,  4,  4,  4,  4,
            2,  2,  2,  2,  2,  2,  2,  2,   1,  1,  1,  1,  1,  1,  1,  1,
            1,  1,  1,  1,  1,  1,  1,  1,   0,  0,  0,  0,  0,  0,  0,  0,
        ],
        PieceType.KNIGHT: [
            -5, -4, -3, -3, -3, -3, -4, -5,  -4, -2,  0,  0,  0,  0, -2, -4,
            -3,  0,  1,  1,  1,  1,  0, -3,  -3,  0,  1,  2,  2,  1,  0, -3,
            -3,  0,  1,  2,  2,  1,  0, -3,  -3,  0,  1,  1,  1,  1,  0, -3,
            -4, -2,  0,  0,  0,  0, -2, -4,  -5, -4, -3, -3, -3, -3, -4, -5,
        ],
        PieceType.BISHOP: [
            -2, -1, -1, -1, -1, -1, -1, -2,  -1,  0,  0,  0,  0,  0,  0, -1,
            -1,  0,  1,  1,  1,  1,  0, -1,  -1,  0,  1,  1,  1,  1,  0, -1,
            -1,  0,  1,  1,  1,  1,  0, -1,  -1,  0,  1,  1,  1,  1,  0, -1,
            -1,  0,  0,  0,  0,  0,  0, -1,  -2, -1, -1, -1, -1, -1, -1, -2,
        ],
        PieceType.ROOK: [
            0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,  0,  0,  0,  0,
            0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,  0,  0,  0,  0,
            0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,  0,  0,  0,  0,
            0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,  0,  0,  0,  0,
        ],
        PieceType.QUEEN: [
            -2, -1, -1,  0,  0, -1, -1, -2,  -1,  0,  0,  0,  0,  0,  0, -1,
            -1,  0,  1,  1,  1,  1,  0, -1,   0,  0,  1,  1,  1,  1,  0,  0,
             0,  0,  1,  1,  1,  1,  0,  0,  -1,  0,  1,  1,  1,  1,  0, -1,
            -1,  0,  0,  0,  0,  0,  0, -1,  -2, -1, -1,  0,  0, -1, -1, -2,
        ],
        PieceType.KING: [
            -5, -4, -3, -2, -2, -3, -4, -5,  -3, -2, -1,  0,  0, -1, -2, -3,
            -3, -1,  2,  3,  3,  2, -1, -3,  -3, -1,  3,  4,  4,  3, -1, -3,
            -3, -1,  3,  4,  4,  3, -1, -3,  -3, -1,  2,  3,  3,  2, -1, -3,
            -3, -3,  0,  0,  0,  0, -3, -3,  -5, -3, -3, -3, -3, -3, -3, -5,
        ],
    }
    # fmt: on

    @staticmethod
    def calculate_material(board: Board) -> float:
        """Calculate material balance from white's perspective.

        Iterates through all piece bitboards and sums piece values using
        standard piece values (pawn=1, knight=3, bishop=3, rook=5, queen=9).

        Args:
            board: Board position to evaluate.

        Returns:
            Material score (white material - black material).
        """
        material = 0.0

        # Calculate material for each piece type
        for piece_type in range(6):  # PAWN through KING
            if piece_type == PieceType.KING:
                continue  # King has no material value

            value = EvaluationUtils.PIECE_VALUES[piece_type]

            # Count white pieces
            white_pieces = board.pieces(Colour.WHITE, piece_type)
            white_count = popcount(white_pieces)
            material += white_count * value

            # Count black pieces
            black_pieces = board.pieces(Colour.BLACK, piece_type)
            black_count = popcount(black_pieces)
            material -= black_count * value

        return material

    @staticmethod
    def count_mobility(board: Board, colour: int) -> int:
        """Count legal moves available for a side.

        Uses MoveGen to generate all legal moves and returns the count.

        Args:
            board: Board position.
            colour: Colour.WHITE or Colour.BLACK.

        Returns:
            Number of legal moves available for the specified colour.
        """
        # Temporarily set side to move if needed
        original_side = board.side_to_move
        board.side_to_move = colour

        # Generate legal moves
        legal_moves = MoveGen.legal_moves(board)
        count = len(legal_moves)

        # Restore original side to move
        board.side_to_move = original_side

        return count

    @staticmethod
    def detect_game_phase(board: Board) -> str:
        """Detect current game phase based on material count.

        Uses total material on the board to determine phase:
        - Opening: Total material > 60 (most pieces on board)
        - Middlegame: Total material between 30 and 60
        - Endgame: Total material <= 30 (few pieces remaining)

        Args:
            board: Board position.

        Returns:
            One of "opening", "middlegame", or "endgame".
        """
        total_material = 0

        # Sum all material (excluding kings)
        for colour in [Colour.WHITE, Colour.BLACK]:
            for piece_type in range(6):
                if piece_type == PieceType.KING:
                    continue

                pieces = board.pieces(colour, piece_type)
                count = popcount(pieces)
                value = EvaluationUtils.PIECE_VALUES[piece_type]
                total_material += count * value

        # Determine phase based on total material
        if total_material > 60:
            return "opening"
        elif total_material > 30:
            return "middlegame"
        else:
            return "endgame"
