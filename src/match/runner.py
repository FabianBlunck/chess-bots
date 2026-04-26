"""Match runner for bot-versus-bot chess games.

This module provides infrastructure for running matches between two bots,
including single games and tournaments with multiple games.
"""

import logging

from chess_python import Bot, Game, GameOverError

from src.match.visualization.visualizer import BoardVisualizer

logger = logging.getLogger(__name__)


class MatchRunner:
    """Runs matches between two chess bots.

    MatchRunner orchestrates complete games between two Bot instances,
    handling move alternation, game termination detection, and result
    recording. Optionally logs moves in long algebraic notation and
    visualizes board positions.

    Attributes:
        white_bot: Bot instance playing as white.
        black_bot: Bot instance playing as black.
        log_moves: Whether to log moves in algebraic notation.
        visualizer: BoardVisualizer instance for rendering.
    """

    def __init__(
        self,
        white_bot: Bot,
        black_bot: Bot,
        log_moves: bool = False,
        visualization_mode: str = "none",
        visualization_output_dir: str | None = None,
    ) -> None:
        """Initialize match runner with two bots.

        Args:
            white_bot: Bot to play as white.
            black_bot: Bot to play as black.
            log_moves: Whether to log moves in algebraic notation.
            visualization_mode: Visualization mode ("none", "console", "image").
            visualization_output_dir: Output directory for image mode.
        """
        self.white_bot = white_bot
        self.black_bot = black_bot
        self.log_moves = log_moves
        self.visualizer = BoardVisualizer(mode=visualization_mode, output_dir=visualization_output_dir)

    def run_match(self) -> str:
        """Run a complete game between the two bots.

        Creates a Game instance and alternates turns between white and black
        bots until the game reaches a terminal state (checkmate, stalemate,
        or draw). If a bot raises an exception during move selection, that
        bot forfeits and the opponent wins.

        Returns:
            Result string: "white", "black", or "draw".

        Note:
            Bot exceptions are caught and treated as forfeits. The exception
            is logged with the bot identifier for debugging.
        """
        # Create game with both bots
        game = Game(white=self.white_bot, black=self.black_bot)

        logger.info("Match started: white_bot vs black_bot")

        move_count = 0

        # Play until game is over
        while not game.is_over():
            try:
                # Get current board and legal moves
                board = game.board
                legal_moves = game.legal_moves()

                # Determine which bot's turn it is
                from chess_python import Colour

                current_bot = self.white_bot if board.side_to_move == Colour.WHITE else self.black_bot
                bot_name = "white_bot" if board.side_to_move == Colour.WHITE else "black_bot"
                player_name = "white" if board.side_to_move == Colour.WHITE else "black"

                # Request move from bot
                move = current_bot.choose_move(board, legal_moves)

                # Log move if requested
                if self.log_moves:
                    logger.info(f"Move {move_count + 1}: {bot_name} plays {move.to_lan()}")

                # Apply move to game
                game.make_move(move)
                move_count += 1

                # Render position after move is applied
                self.visualizer.render_position(
                    board=game.board, move_number=move_count, last_move=move, player_name=player_name
                )

            except GameOverError:
                # Game ended (should be caught by is_over() check, but handle anyway)
                break

            except Exception as e:
                # Bot raised an exception - forfeit
                from chess_python import Colour

                forfeiting_bot = "white_bot" if board.side_to_move == Colour.WHITE else "black_bot"
                winner = "black" if board.side_to_move == Colour.WHITE else "white"

                logger.error(f"{forfeiting_bot} raised exception and forfeits: {e}", exc_info=True)
                logger.info(f"Match ended: {winner} wins by forfeit")

                return winner

        # Game ended normally - get result
        result = game.result()
        logger.info(f"Match ended: {result}")

        # Render final position
        self.visualizer.render_final_position(board=game.board, result=result)

        return result

    def run_tournament(self, num_games: int) -> dict[str, int]:
        """Run multiple games and aggregate results.

        Runs num_games matches between the two bots and counts wins and draws.
        Each game uses the same bot instances, so bots maintain any internal
        state across games.

        Args:
            num_games: Number of games to play.

        Returns:
            Dictionary with keys "white_wins", "black_wins", "draws" mapping
            to integer counts.

        Note:
            Progress is logged after each game. For large tournaments, this
            provides feedback on completion status.
        """
        results = {"white_wins": 0, "black_wins": 0, "draws": 0}

        logger.info(f"Tournament started: {num_games} games")

        for game_num in range(1, num_games + 1):
            result = self.run_match()

            if result == "white":
                results["white_wins"] += 1
            elif result == "black":
                results["black_wins"] += 1
            else:  # draw
                results["draws"] += 1

            # Log progress every 10 games or on final game
            if game_num % 10 == 0 or game_num == num_games:
                logger.info(
                    f"Tournament progress: {game_num}/{num_games} games complete. "
                    f"White: {results['white_wins']}, Black: {results['black_wins']}, "
                    f"Draws: {results['draws']}"
                )

        logger.info(
            f"Tournament complete: White wins: {results['white_wins']}, "
            f"Black wins: {results['black_wins']}, Draws: {results['draws']}"
        )

        return results
