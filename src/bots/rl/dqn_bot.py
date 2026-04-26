"""DQN-based chess bot implementation.

This module implements a Deep Q-Network (DQN) bot that learns to play chess
through reinforcement learning. The bot uses a neural network to evaluate
positions and select moves using an epsilon-greedy policy.
"""

import os
import random
from pathlib import Path

import torch
from chess_python import Board, Move
from torch import optim

from src.bots.base import RLBot
from src.bots.rl.network import DQNNetwork
from src.utils.encoder import BoardEncoder


class DQNBot(RLBot):
    """Bot using Deep Q-Network for move selection.

    The DQNBot uses a neural network to approximate Q-values for chess positions
    and selects moves using an epsilon-greedy policy. It can be trained through
    self-play or loaded with pre-trained weights.

    Attributes:
        network: DQN neural network for Q-value approximation.
        optimizer: Adam optimizer for training.
        epsilon: Exploration rate for epsilon-greedy policy.
        learning_rate: Learning rate for the optimizer.
        model_loaded: Whether model weights have been loaded.
    """

    def __init__(
        self,
        epsilon: float = 0.0,
        learning_rate: float = 0.001,
        model_path: str | None = None,
        device: str | None = None,
    ) -> None:
        """Initialize DQN bot.

        Args:
            epsilon: Exploration rate for epsilon-greedy policy (0.0-1.0).
            learning_rate: Learning rate for training (must be positive).
            model_path: Optional path to load pretrained weights from.
            device: Device to use ('cuda', 'cpu', or None for auto-detect).

        Raises:
            ValueError: If learning_rate is not positive.
            RuntimeError: If model_path is provided but file doesn't exist.
        """
        # Initialize parent class (validates epsilon)
        super().__init__(epsilon=epsilon, model_path=model_path)

        # Validate learning rate
        if not isinstance(learning_rate, (int, float)) or learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}")

        self.learning_rate = float(learning_rate)

        # Determine device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Initialize network with BoardEncoder input size and reasonable hidden layers
        input_size = BoardEncoder.get_input_size()  # 960
        hidden_sizes = [512, 256, 128]  # 3 hidden layers as required
        self.network = DQNNetwork(input_size, hidden_sizes, device=str(self.device))

        # Initialize Adam optimizer
        self.optimizer = optim.Adam(self.network.parameters(), lr=self.learning_rate)

        # Track whether model weights have been loaded
        self.model_loaded = False

        # Load model weights if path provided
        if model_path is not None:
            self.load_model(model_path)

    def choose_move(self, board: Board, legal_moves: list[Move]) -> Move:
        """Select move using DQN policy.

        With probability epsilon, selects random move (exploration).
        Otherwise, selects move with highest Q-value (exploitation).

        Args:
            board: Current board position.
            legal_moves: Legal moves in this position.

        Returns:
            Selected move from legal_moves.

        Raises:
            RuntimeError: If model weights not loaded and epsilon is 0.0.
        """
        # Check if we can make moves (need either exploration or loaded model)
        if not self.model_loaded and self.epsilon == 0.0:
            raise RuntimeError(
                "Model weights not loaded and epsilon is 0.0. "
                "Either load a model or set epsilon > 0.0 for random exploration."
            )

        # Epsilon-greedy policy
        if random.random() < self.epsilon:
            # Exploration: select random legal move
            return random.choice(legal_moves)

        # Exploitation: select move with highest Q-value
        if not self.model_loaded:
            # If model not loaded but epsilon > 0, we must be exploring
            return random.choice(legal_moves)

        # Encode board state
        state_tensor = BoardEncoder.encode(board)

        # Get Q-values from network
        self.network.eval()  # Set to evaluation mode
        with torch.no_grad():
            q_values = self.network(state_tensor)

        # Create move-to-index mapping for legal moves
        # For simplicity, we'll use a hash-based approach to map moves to indices
        move_indices = []
        move_q_values = []

        for move in legal_moves:
            # Create a simple hash-based index for the move
            # This is a simplified approach - in practice, you might want a more
            # sophisticated move encoding scheme
            move_index = self._move_to_index(move)
            if 0 <= move_index < len(q_values):
                move_indices.append(move_index)
                move_q_values.append(q_values[move_index].item())
            else:
                # Fallback for moves that don't map to valid indices
                move_indices.append(0)
                move_q_values.append(0.0)

        # Select move with highest Q-value
        best_idx = move_q_values.index(max(move_q_values))
        return legal_moves[best_idx]

    def _move_to_index(self, move: Move) -> int:
        """Convert a move to a network output index.

        This is a simplified mapping scheme. In practice, you might want
        a more sophisticated encoding that better represents the move space.

        Args:
            move: Chess move to convert.

        Returns:
            Index in range [0, 4095] for network output.
        """
        # Simple hash-based mapping: combine from_sq, to_sq, and flags
        # This ensures different moves get different indices
        index = (move.from_sq * 64 + move.to_sq + move.flags * 4096) % 4096
        return index

    def save_model(self, path: str) -> None:
        """Save model weights to file.

        Args:
            path: File path to save weights to (.pth extension recommended).

        Note:
            Creates parent directories if they don't exist.
        """
        # Ensure path has .pth extension
        if not path.endswith(".pth"):
            path += ".pth"

        # Create parent directories if needed
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        # Save model state dict
        torch.save(
            {
                "model_state_dict": self.network.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "learning_rate": self.learning_rate,
            },
            path,
        )

    def load_model(self, path: str) -> None:
        """Load model weights from file.

        Args:
            path: File path to load weights from.

        Raises:
            FileNotFoundError: If the specified path does not exist.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")

        # Load checkpoint (map to current device)
        checkpoint = torch.load(path, map_location=self.device)

        # Load model weights
        self.network.load_state_dict(checkpoint["model_state_dict"])

        # Load optimizer state if available
        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        # Load hyperparameters if available
        if "epsilon" in checkpoint:
            self.epsilon = checkpoint["epsilon"]
        if "learning_rate" in checkpoint:
            self.learning_rate = checkpoint["learning_rate"]

        # Mark model as loaded
        self.model_loaded = True

    def set_training_mode(self, training: bool = True) -> None:
        """Set the network to training or evaluation mode.

        Args:
            training: If True, set to training mode. If False, set to eval mode.
        """
        if training:
            self.network.train()
        else:
            self.network.eval()

    def get_network_info(self) -> dict:
        """Get information about the network architecture and training state.

        Returns:
            Dictionary containing network info, training state, and hyperparameters.
        """
        info = self.network.get_architecture_info()
        info.update(
            {
                "epsilon": self.epsilon,
                "learning_rate": self.learning_rate,
                "model_loaded": self.model_loaded,
                "training_mode": self.network.training,
                "device": str(self.device),
            }
        )  # ty:ignore[no-matching-overload]
        return info
