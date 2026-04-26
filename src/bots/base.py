"""Base classes for all chess bots.

This module defines abstract base classes for different bot types:
- SimpleBot: Search-based bots using alpha-beta pruning with custom evaluation
- RLBot: Reinforcement learning bots using neural networks
"""

import logging
from abc import ABC, abstractmethod

from chess_python import Board, Bot, Move

from src.search.alpha_beta import AlphaBetaSearch

logger = logging.getLogger(__name__)


class SimpleBot(Bot, ABC):
    """Base class for search-based bots using alpha-beta pruning.

    SimpleBot provides the search infrastructure for evaluation-based bots.
    Subclasses must implement the evaluate() method to define their strategy.

    Attributes:
        search_depth: Maximum number of plies (half-moves) to search ahead (1-10).
        time_limit_ms: Time budget per move in milliseconds (default: 2000ms = 2 seconds).
        last_move: The last move made by this bot (to avoid immediate reversals).
    """

    def __init__(self, search_depth: int = 5, time_limit_ms: int = 2000) -> None:
        """Initialize simple bot with search depth and time limit.

        Args:
            search_depth: Maximum depth to search in plies (won't exceed this).
            time_limit_ms: Time budget per move in milliseconds.

        Raises:
            ValueError: If search_depth is < 1 or time_limit_ms is < 100.
        """
        if not isinstance(search_depth, int) or search_depth < 1:
            raise ValueError(f"search_depth must be a positive integer, got {search_depth}")

        if not isinstance(time_limit_ms, int) or time_limit_ms < 100:
            raise ValueError(f"time_limit_ms must be at least 100ms, got {time_limit_ms}")

        if search_depth > 10:
            logger.warning(
                f"search_depth of {search_depth} exceeds recommended maximum of 10. "
                "Time limit will prevent excessive search time."
            )

        self.search_depth = search_depth
        self.time_limit_ms = time_limit_ms
        self.last_move: Move | None = None

    def choose_move(self, board: Board, legal_moves: list[Move]) -> Move:
        """Select best move using alpha-beta search with time limit.

        Uses iterative deepening with alpha-beta pruning to search as deep
        as possible within the time budget, evaluating leaf positions with
        the evaluate() method.

        Args:
            board: Current board position (read-only).
            legal_moves: List of legal moves in this position.

        Returns:
            Best move according to evaluation function.

        Raises:
            RuntimeError: If search fails to find a move (should not happen
                         if legal_moves is non-empty).
        """
        # Use iterative deepening with time limit
        best_move = AlphaBetaSearch.search_with_time_limit(
            board=board,
            max_depth=self.search_depth,
            time_limit_ms=self.time_limit_ms,
            evaluator=self.evaluate,
        )

        if best_move is None:
            raise RuntimeError("Alpha-beta search failed to find a move")

        # Remember this move for next time
        self.last_move = best_move

        return best_move

    @abstractmethod
    def evaluate(self, board: Board) -> float:
        """Evaluate board position from current side's perspective.

        This method must be implemented by subclasses to define their
        evaluation strategy (material, positional, mobility, etc.).

        Args:
            board: Board position to evaluate.

        Returns:
            Evaluation score in range [-100, 100].
            Positive values favor white, negative values favor black.
            The score is always from the current side to move's perspective.

        Note:
            This method is called at leaf nodes during alpha-beta search.
            It should be deterministic and relatively fast.
        """


class RLBot(Bot, ABC):
    """Base class for reinforcement learning bots.

    RLBot provides the interface for neural network-based bots that learn
    through training. Subclasses must implement move selection and model
    persistence methods.

    Attributes:
        epsilon: Exploration rate for epsilon-greedy policy (0.0-1.0).
                 0.0 = pure exploitation, 1.0 = pure exploration.
    """

    def __init__(self, epsilon: float = 0.0, model_path: str | None = None) -> None:
        """Initialize RL bot.

        Args:
            epsilon: Exploration rate for epsilon-greedy policy (0.0-1.0).
            model_path: Optional path to load pretrained model weights from.

        Raises:
            ValueError: If epsilon is not in range [0.0, 1.0].
        """
        if not isinstance(epsilon, (int, float)) or epsilon < 0.0 or epsilon > 1.0:
            raise ValueError(f"epsilon must be a float between 0.0 and 1.0, got {epsilon}")

        self.epsilon = float(epsilon)
        self.model_path = model_path

    @abstractmethod
    def save_model(self, path: str) -> None:
        """Save model weights to file.

        Args:
            path: File path to save weights to (should use .pth extension
                  for PyTorch or .h5 for TensorFlow).

        Note:
            Implementation should create parent directories if they don't exist.
        """

    @abstractmethod
    def load_model(self, path: str) -> None:
        """Load model weights from file.

        Args:
            path: File path to load weights from.

        Raises:
            FileNotFoundError: If the specified path does not exist.

        Note:
            After loading, the bot should be ready to make moves using
            the loaded weights.
        """
