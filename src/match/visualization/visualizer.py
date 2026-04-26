"""BoardVisualizer coordinator for chess match visualization.

This module provides the main coordinator class that manages visualization
based on the configured mode (none, console, or image).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.match.visualization.console_renderer import ConsoleRenderer

if TYPE_CHECKING:
    from chess_python import Board, Move


class BoardVisualizer:
    """Coordinates board visualization during matches.

    Manages visualization mode selection and delegates rendering to appropriate
    renderers. Supports three modes: "none" (no visualization), "console"
    (terminal output), and "image" (PNG file generation).

    Attributes:
        mode: Visualization mode ("none", "console", or "image").
        renderer: Active renderer instance or None if mode is "none".
    """

    def __init__(self, mode: str = "none", output_dir: str | None = None) -> None:
        """Initialize visualizer with specified mode.

        Args:
            mode: One of "none", "console", or "image".
            output_dir: Directory for image output (required if mode="image").

        Raises:
            ValueError: If mode is invalid or output_dir missing for image mode.
        """
        valid_modes = ("none", "console", "image")
        if mode not in valid_modes:
            raise ValueError(f"Invalid visualization_mode: '{mode}'. Must be one of: {', '.join(valid_modes)}")

        if mode == "image" and output_dir is None:
            raise ValueError("output_dir is required when visualization_mode is 'image'")

        self.mode = mode
        self.renderer = None

        if mode == "console":
            self.renderer = ConsoleRenderer()
        elif mode == "image":
            # ImageRenderer will be implemented later
            from src.match.visualization.image_renderer import ImageRenderer

            self.renderer = ImageRenderer(output_dir)

    def render_position(
        self,
        board: Board,
        move_number: int,
        last_move: Move | None,
        player_name: str,
    ) -> None:
        """Render current board position with move context.

        Displays the board state after a move has been applied, along with
        contextual information about the move (move number, player, algebraic
        notation).

        Args:
            board: Current board state.
            move_number: Current move number (1-indexed).
            last_move: Move that was just played (None for initial position).
            player_name: Name of player who made the move ("white" or "black").
        """
        # No-op when mode is "none"
        if self.mode == "none":
            return

        # Format move context
        if last_move is not None:
            move_notation = last_move.to_lan()
            context = f"Move {move_number}: {player_name} plays {move_notation}"
        else:
            context = "Initial position"

        # Render based on mode
        if self.mode == "console":
            try:
                print(f"\n{context}")
                board_str = self.renderer.render(board)
                print(board_str)
            except UnicodeEncodeError:
                # Handle Windows console encoding issues
                print(f"\n{context}")
                board_str = self.renderer.render(board)
                print(board_str.encode("utf-8", errors="replace").decode("utf-8", errors="replace"))
        elif self.mode == "image":
            # ImageRenderer will handle file generation
            self.renderer.render(board)

    def render_final_position(self, board: Board, result: str) -> None:
        """Render final board position with game result.

        Displays the final board state along with the game outcome.

        Args:
            board: Final board state.
            result: Game result ("white", "black", or "draw").
        """
        # No-op when mode is "none"
        if self.mode == "none":
            return

        # Format result message
        if result == "draw":
            result_msg = "Game Over: Draw"
        else:
            result_msg = f"Game Over: {result.capitalize()} wins"

        # Render based on mode
        if self.mode == "console":
            try:
                print(f"\n{result_msg}")
                board_str = self.renderer.render(board)
                print(board_str)
            except UnicodeEncodeError:
                # Handle Windows console encoding issues
                print(f"\n{result_msg}")
                board_str = self.renderer.render(board)
                print(board_str.encode("utf-8", errors="replace").decode("utf-8", errors="replace"))
        elif self.mode == "image":
            # ImageRenderer will handle file generation
            self.renderer.render(board)
