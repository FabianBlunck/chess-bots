"""Experience replay buffer for DQN training.

This module provides the Experience dataclass and ExperienceReplay buffer
for storing and sampling training experiences in reinforcement learning.
"""

import random
from collections import deque
from dataclasses import dataclass

import torch


@dataclass
class Experience:
    """Single experience tuple for DQN training.

    Attributes:
        state: Encoded board state tensor.
        action: Move index representing the action taken.
        reward: Reward received after taking the action.
        next_state: Encoded board state tensor after the action.
        done: Whether the episode terminated after this action.
    """

    state: torch.Tensor
    action: int
    reward: float
    next_state: torch.Tensor
    done: bool


class ExperienceReplay:
    """Circular buffer for storing and sampling experiences.

    Implements FIFO eviction when the buffer reaches capacity.
    Supports random batch sampling for training.

    Attributes:
        capacity: Maximum number of experiences to store.
        buffer: Deque storing experiences with automatic FIFO eviction.
    """

    def __init__(self, capacity: int = 10000) -> None:
        """Initialize replay buffer.

        Args:
            capacity: Maximum number of experiences to store.
                Must be positive.

        Raises:
            ValueError: If capacity is not positive.
        """
        if capacity <= 0:
            raise ValueError(f"Capacity must be positive, got {capacity}")

        self.capacity = capacity
        self.buffer: deque[Experience] = deque(maxlen=capacity)

    def push(self, experience: Experience) -> None:
        """Add experience to buffer.

        If the buffer is at capacity, removes the oldest experience
        automatically (FIFO eviction).

        Args:
            experience: Experience tuple to add to the buffer.
        """
        self.buffer.append(experience)

    def sample(self, batch_size: int) -> list[Experience]:
        """Sample random batch of experiences.

        Args:
            batch_size: Number of experiences to sample.
                Must be positive and not exceed buffer size.

        Returns:
            List of randomly sampled experiences.

        Raises:
            ValueError: If batch_size is invalid (non-positive or
                exceeds buffer size).
        """
        if batch_size <= 0:
            raise ValueError(f"Batch size must be positive, got {batch_size}")

        if batch_size > len(self.buffer):
            raise ValueError(
                f"Cannot sample {batch_size} experiences from buffer with only {len(self.buffer)} experiences"
            )

        return random.sample(list(self.buffer), batch_size)

    def __len__(self) -> int:
        """Return current buffer size.

        Returns:
            Number of experiences currently stored in the buffer.
        """
        return len(self.buffer)
