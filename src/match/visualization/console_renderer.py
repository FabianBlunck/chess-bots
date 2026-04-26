"""Console-based chess board renderer using Unicode symbols.

This module provides a ConsoleRenderer class that renders chess board positions
as Unicode text suitable for terminal display. It uses Unicode chess symbols
(♔♕♖♗♘♙ for white, ♚♛♜♝♞♟ for black) and alternating background characters
to distinguish light and dark squares.
"""

from __future__ import annotations

from chess_python import Board, Colour
from chess_python.core.board import PieceType


class ConsoleRenderer:
    """Renders board positions as Unicode text in terminal.

    Uses Unicode chess symbols and alternating background characters to
    distinguish light and dark squares. Displays file labels (a-h) along
    the bottom edge and rank labels (1-8) along the left edge.

    Attributes:
        PIECE_SYMBOLS: Mapping of (colour, piece_type) to Unicode symbols.
    """

    # Unicode chess symbols: white pieces (U+2654-U+2659), black pieces (U+265A-U+265F)
    PIECE_SYMBOLS: dict[tuple[int, int], str] = {
        (Colour.WHITE, PieceType.KING): "♔",
        (Colour.WHITE, PieceType.QUEEN): "♕",
        (Colour.WHITE, PieceType.ROOK): "♖",
        (Colour.WHITE, PieceType.BISHOP): "♗",
        (Colour.WHITE, PieceType.KNIGHT): "♘",
        (Colour.WHITE, PieceType.PAWN): "♙",
        (Colour.BLACK, PieceType.KING): "♚",
        (Colour.BLACK, PieceType.QUEEN): "♛",
        (Colour.BLACK, PieceType.ROOK): "♜",
        (Colour.BLACK, PieceType.BISHOP): "♝",
        (Colour.BLACK, PieceType.KNIGHT): "♞",
        (Colour.BLACK, PieceType.PAWN): "♟",
    }

    def render(self, board: Board) -> str:
        """Render board as Unicode string.

        Args:
            board: Board state to render.

        Returns:
            Multi-line string representation of the board with file/rank labels.
        """
        lines = []

        # Render board from rank 8 (top) to rank 1 (bottom)
        for rank in range(7, -1, -1):
            # Add rank label at start of line
            line_parts = [f"{rank + 1} "]

            # Render each file (a-h)
            for file in range(8):
                square = rank * 8 + file
                is_light_square = (rank + file) % 2 == 0
                square_str = self._render_square(board, square, is_light_square)
                line_parts.append(square_str)

            lines.append("".join(line_parts))

        # Add file labels along bottom edge
        file_labels = "  a b c d e f g h"
        lines.append(file_labels)

        return "\n".join(lines)

    def _render_square(self, board: Board, square: int, is_light_square: bool) -> str:
        """Render a single square with piece or empty space.

        Args:
            board: Board state.
            square: Square index (0-63).
            is_light_square: Whether this is a light square.

        Returns:
            String representation of the square (2 characters: piece/space + space).
        """
        piece_info = board.piece_at(square)

        if piece_info is not None:
            colour, piece_type = piece_info
            symbol = self.PIECE_SYMBOLS[(colour, piece_type)]
        else:
            # Use different background characters for light/dark squares
            symbol = "·" if is_light_square else " "

        # Add space after symbol for better spacing
        return f"{symbol} "
