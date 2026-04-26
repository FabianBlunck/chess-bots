"""DQN neural network implementation for chess position evaluation."""

from collections.abc import Sequence

import torch
from torch import nn


class DQNNetwork(nn.Module):
    """Deep Q-Network for chess position evaluation.

    Architecture:
        - Input: Encoded board state (variable size based on encoding)
        - Hidden: 3+ fully connected layers with ReLU activation
        - Output: Q-values for all possible moves (4096 dimensions)

    The network takes an encoded board state and outputs Q-values for all
    possible chess moves. The output dimension is fixed at 4096 to handle
    the maximum number of possible moves in any chess position.
    """

    def __init__(self, input_size: int, hidden_sizes: Sequence[int], device: str | None = None) -> None:
        """Initialize DQN architecture.

        Args:
            input_size: Size of encoded board state (e.g., 960 for 15x64 encoding).
            hidden_sizes: List of hidden layer sizes (minimum 3 layers required).
            device: Device to place the network on ('cuda', 'cpu', or None for auto-detect).

        Raises:
            ValueError: If hidden_sizes has fewer than 3 layers.
            ValueError: If input_size or any hidden size is not positive.
        """
        super().__init__()

        # Validate inputs
        if len(hidden_sizes) < 3:
            raise ValueError(f"At least 3 hidden layers required, got {len(hidden_sizes)}")

        if input_size <= 0:
            raise ValueError(f"Input size must be positive, got {input_size}")

        if any(size <= 0 for size in hidden_sizes):
            raise ValueError("All hidden layer sizes must be positive")

        # Determine device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Store configuration
        self.input_size = input_size
        self.hidden_sizes = list(hidden_sizes)
        self.output_size = 4096  # Maximum possible chess moves

        # Build network layers
        layers = []

        # Input to first hidden layer
        layers.extend([nn.Linear(input_size, hidden_sizes[0]), nn.ReLU()])

        # Hidden layers
        for i in range(len(hidden_sizes) - 1):
            layers.extend([nn.Linear(hidden_sizes[i], hidden_sizes[i + 1]), nn.ReLU()])

        # Final output layer (no activation - raw Q-values)
        layers.append(nn.Linear(hidden_sizes[-1], self.output_size))

        # Create sequential network
        self.network = nn.Sequential(*layers)

        # Initialize weights using default PyTorch initialization
        # (Xavier uniform for linear layers, which is appropriate for ReLU)
        self._initialize_weights()

        # Move network to device
        self.to(self.device)

    def _initialize_weights(self) -> None:
        """Initialize network weights using Xavier uniform initialization.

        This is appropriate for ReLU activation functions and provides
        good starting conditions for training.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through network.

        Args:
            x: Encoded board state tensor of shape (batch_size, input_size)
               or (input_size,) for single sample.

        Returns:
            Q-values tensor of shape (batch_size, 4096) or (4096,) for single sample.
            Each element represents the Q-value for a possible move index.

        Raises:
            RuntimeError: If input tensor has wrong dimensions.
        """
        # Move input to same device as network
        x = x.to(self.device)

        # Handle both single samples and batches
        if x.dim() == 1:
            # Single sample: (input_size,)
            if x.size(0) != self.input_size:
                raise RuntimeError(f"Expected input size {self.input_size}, got {x.size(0)}")
        elif x.dim() == 2:
            # Batch: (batch_size, input_size)
            if x.size(1) != self.input_size:
                raise RuntimeError(f"Expected input size {self.input_size}, got {x.size(1)}")
        else:
            raise RuntimeError(f"Expected 1D or 2D input tensor, got {x.dim()}D")

        return self.network(x)

    def get_architecture_info(self) -> dict[str, int | list[int] | str]:
        """Get information about the network architecture.

        Returns:
            Dictionary containing input_size, hidden_sizes, output_size,
            total_parameters, and device.
        """
        total_params = sum(p.numel() for p in self.parameters())

        return {
            "input_size": self.input_size,
            "hidden_sizes": self.hidden_sizes,
            "output_size": self.output_size,
            "total_parameters": total_params,
            "device": str(self.device),
        }
