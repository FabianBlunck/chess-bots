"""Alpha-beta pruning search implementation.

This module provides a stateless alpha-beta search algorithm for minimax
tree traversal with pruning. Used by all simple bots for move selection.
"""

import time
from collections.abc import Callable

from chess_python import Board, Move, MoveGen


class AlphaBetaSearch:
    """Alpha-beta pruning search implementation.

    Stateless utility class for minimax search with alpha-beta pruning.
    All methods are static; no instance state is maintained.
    """

    @staticmethod
    def search_with_time_limit(
        board: Board,
        max_depth: int,
        time_limit_ms: int,
        evaluator: Callable[[Board], float],
    ) -> Move | None:
        """Perform iterative deepening search with time limit.

        Searches progressively deeper until time runs out, always returning
        the best move found so far. This ensures we get a move within the
        time budget while searching as deep as possible.

        Args:
            board: Current board position (will be modified and restored).
            max_depth: Maximum depth to search (won't exceed this).
            time_limit_ms: Time budget in milliseconds.
            evaluator: Function to evaluate leaf positions.

        Returns:
            Best move found within the time limit.
        """
        start_time = time.time()
        time_limit_sec = time_limit_ms / 1000.0
        best_move = None

        # Iterative deepening: search depth 1, 2, 3, ... until time runs out
        for depth in range(1, max_depth + 1):
            elapsed = time.time() - start_time
            remaining = time_limit_sec - elapsed

            # Stop if we don't have enough time for another iteration
            # Estimate: next depth takes ~10x longer than current depth
            if depth > 1 and remaining < (elapsed / (depth - 1)) * 10:
                break

            # Search at this depth
            _, move = AlphaBetaSearch.search(
                board=board,
                depth=depth,
                alpha=float("-inf"),
                beta=float("inf"),
                evaluator=evaluator,
            )

            if move is not None:
                best_move = move

            # Check if we've exceeded time limit
            elapsed = time.time() - start_time
            if elapsed >= time_limit_sec:
                break

        return best_move

    @staticmethod
    def search(
        board: Board, depth: int, alpha: float, beta: float, evaluator: Callable[[Board], float]
    ) -> tuple[float, Move | None]:
        """Perform alpha-beta search to find the best move.

        Uses minimax algorithm with alpha-beta pruning to efficiently
        search the game tree. Recursively explores moves up to the
        specified depth, pruning branches that cannot affect the result.

        Args:
            board: Current board position (will be modified and restored).
            depth: Remaining depth to search (0 = leaf node).
            alpha: Alpha bound for pruning (best score for maximizing player).
            beta: Beta bound for pruning (best score for minimizing player).
            evaluator: Function to evaluate leaf positions, returns float
                      in range [-100, 100] from current side's perspective.

        Returns:
            Tuple of (best_score, best_move).
            - best_score: Evaluation of the best line found.
            - best_move: Best move to play (None at leaf nodes).

        Notes:
            - Handles terminal positions (checkmate, stalemate).
            - Uses board.apply() and board.undo() for move exploration.
            - Evaluation is always from the current side's perspective.
        """
        # Generate legal moves for current position
        legal_moves = MoveGen.legal_moves(board)

        # Terminal position handling
        if len(legal_moves) == 0:
            # No legal moves: checkmate or stalemate
            if board.in_check(board.side_to_move):
                # Checkmate: return worst possible score
                return -100.0, None
            else:
                # Stalemate: return draw score
                return 0.0, None

        # Leaf node: evaluate position
        if depth == 0:
            score = evaluator(board)
            return score, None

        # Simple move ordering: prioritize captures
        # This improves alpha-beta pruning effectiveness
        # Captures have non-zero flags or target occupied squares
        captures = []
        quiet_moves = []

        for move in legal_moves:
            # Promotions and captures have flags or target occupied squares
            # Check flags first (cheaper than piece_at lookup)
            if move.flags != 0:  # Promotion, en passant, or special move
                captures.append(move)
            else:
                quiet_moves.append(move)

        # Search captures first, then quiet moves
        ordered_moves = captures + quiet_moves

        # Recursive search with alpha-beta pruning
        best_move = None
        best_score = float("-inf")

        for move in ordered_moves:
            # Apply move and search recursively
            record = board.apply(move)

            # Recursive call with negated bounds (opponent's perspective)
            # Negate the returned score to convert back to our perspective
            score, _ = AlphaBetaSearch.search(board, depth - 1, -beta, -alpha, evaluator)
            score = -score

            # Undo move to restore board state
            board.undo(record)

            # Update best score and move
            if score > best_score:
                best_score = score
                best_move = move

            # Alpha-beta pruning
            alpha = max(alpha, score)
            if alpha >= beta:
                # Beta cutoff: this branch is too good for the opponent
                break

        return best_score, best_move
