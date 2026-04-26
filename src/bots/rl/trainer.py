"""DQN training pipeline for chess bots.

This module implements the training infrastructure for DQN-based chess bots,
including self-play episode generation, experience collection, and network
updates using the Deep Q-Learning algorithm.
"""

import copy
import logging
import os
from pathlib import Path

import torch
import torch.nn.functional as f
from chess_python import Colour, Game

from src.bots.rl.dqn_bot import DQNBot
from src.utils.encoder import BoardEncoder
from src.utils.replay_buffer import Experience, ExperienceReplay

_logger = logging.getLogger("chess-bots")

# Suppress chess game move logs during training
_chess_logger = logging.getLogger("chess-python")
_chess_logger.setLevel(logging.WARNING)


class DQNTrainer:
    """Training pipeline for DQN bots using self-play.

    The trainer manages the complete training loop: self-play episode generation,
    experience collection in a replay buffer, network updates using the Bellman
    equation, and periodic target network updates for training stability.

    Attributes:
        bot: DQN bot to train.
        target_network: Target network for stable Q-learning updates.
        replay_buffer: Experience replay buffer for storing training data.
        optimizer: PyTorch optimizer for network updates.
        batch_size: Size of training batches.
        gamma: Discount factor for future rewards.
        target_update_freq: Steps between target network updates.
        step_count: Total number of training steps performed.
    """

    def __init__(
        self,
        bot: DQNBot,
        buffer_capacity: int = 10000,
        batch_size: int = 32,
        gamma: float = 0.99,
        target_update_freq: int = 1000,
    ) -> None:
        """Initialize trainer.

        Args:
            bot: DQN bot to train. Must be a DQNBot instance.
            buffer_capacity: Maximum size of the experience replay buffer.
            batch_size: Number of experiences to sample for each training update.
            gamma: Discount factor for future rewards (0.0-1.0).
            target_update_freq: Number of training steps between target network updates.

        Raises:
            ValueError: If parameters are invalid.
            TypeError: If bot is not a DQNBot instance.
        """
        # Validate inputs
        if not isinstance(bot, DQNBot):
            raise TypeError(f"Expected DQNBot instance, got {type(bot)}")

        if buffer_capacity <= 0:
            raise ValueError(f"Buffer capacity must be positive, got {buffer_capacity}")

        if batch_size <= 0:
            raise ValueError(f"Batch size must be positive, got {batch_size}")

        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f"Gamma must be in [0.0, 1.0], got {gamma}")

        if target_update_freq <= 0:
            raise ValueError(f"Target update frequency must be positive, got {target_update_freq}")

        # Store configuration
        self.bot = bot
        self.batch_size = batch_size
        self.gamma = gamma
        self.target_update_freq = target_update_freq
        self.step_count = 0
        self.device = bot.device  # Use same device as bot

        # Initialize target network (deep copy of bot's network)
        self.target_network = copy.deepcopy(self.bot.network)
        self.target_network.eval()  # Target network is always in eval mode

        # Initialize experience replay buffer
        self.replay_buffer = ExperienceReplay(capacity=buffer_capacity)

        # Use the bot's optimizer for training
        self.optimizer = self.bot.optimizer

        _logger.info(
            f"DQNTrainer initialized: buffer_capacity={buffer_capacity}, "
            f"batch_size={batch_size}, gamma={gamma}, "
            f"target_update_freq={target_update_freq}, device={self.device}"
        )

    def play_episode(self) -> float:
        """Play one self-play game and collect experiences.

        Creates a game where the bot plays against itself, collecting
        (state, action, reward, next_state, done) tuples for training.
        Experiences are stored in the replay buffer.

        Returns:
            Total reward accumulated during the episode.

        Note:
            The bot plays both white and black sides. Rewards are calculated
            from the perspective of the side that made each move.
        """
        # Create a game with the bot playing both sides
        game = Game(white=self.bot, black=self.bot)

        episode_experiences = []
        total_reward = 0.0

        _logger.debug("Starting self-play episode")

        # Play the game until completion
        while not game.is_over():
            # Get current state
            current_board = game.board
            legal_moves = game.legal_moves()
            current_state = BoardEncoder.encode(current_board)
            current_side = current_board.side_to_move

            # Bot chooses move
            try:
                chosen_move = self.bot.choose_move(current_board, legal_moves)
                action_index = self.bot._move_to_index(chosen_move)

                # Apply move and get new state
                game.make_move(chosen_move)
                next_board = game.board
                next_state = BoardEncoder.encode(next_board)

                # Calculate reward based on game outcome
                reward = self._calculate_reward(game, current_side)
                total_reward += reward

                # Check if game is done
                done = game.is_over()

                # Store experience
                experience = Experience(
                    state=current_state,
                    action=action_index,
                    reward=reward,
                    next_state=next_state,
                    done=done,
                )
                episode_experiences.append(experience)

            except Exception as e:
                _logger.warning(f"Error during move selection: {e}")
                # If bot fails, end episode with negative reward
                reward = -1.0
                total_reward += reward
                done = True

                # Create terminal experience
                experience = Experience(
                    state=current_state,
                    action=0,  # Dummy action
                    reward=reward,
                    next_state=current_state,  # Same state
                    done=done,
                )
                episode_experiences.append(experience)
                break

        # Add all experiences to replay buffer
        for experience in episode_experiences:
            self.replay_buffer.push(experience)

        _logger.debug(
            f"Episode completed: {len(episode_experiences)} experiences, "
            f"total_reward={total_reward:.3f}, game_result={game.result() if game.is_over() else 'incomplete'}"
        )

        return total_reward

    def _calculate_reward(self, game: Game, side_to_move: int) -> float:
        """Calculate reward for a move based on game state.

        Args:
            game: Current game instance.
            side_to_move: The side that made the move (Colour.WHITE or Colour.BLACK).

        Returns:
            Reward value for the move. Positive for good outcomes, negative for bad.
        """
        if not game.is_over():
            # Game continues - small positive reward for making a legal move
            return 0.01

        # Game is over - calculate final reward
        result = game.result()

        if result == "draw":
            return 0.0
        elif (result == "white" and side_to_move == Colour.WHITE) or (
            result == "black" and side_to_move == Colour.BLACK
        ):
            # This side won
            return 1.0
        else:
            # This side lost
            return -1.0

    def update_network(self) -> float:
        """Sample batch from replay buffer and perform one gradient update.

        Uses the DQN algorithm with target network for stable training.
        Calculates target Q-values using the Bellman equation and updates
        the main network to minimize the temporal difference error.

        Returns:
            Training loss for this batch.

        Raises:
            ValueError: If replay buffer has insufficient experiences.
        """
        # Check if we have enough experiences
        if len(self.replay_buffer) < self.batch_size:
            raise ValueError(
                f"Insufficient experiences for training: need {self.batch_size}, have {len(self.replay_buffer)}"
            )

        # Sample batch from replay buffer
        batch = self.replay_buffer.sample(self.batch_size)

        # Extract batch components and move to device
        states = torch.stack([exp.state for exp in batch]).to(self.device)
        actions = torch.tensor([exp.action for exp in batch], dtype=torch.long, device=self.device)
        rewards = torch.tensor([exp.reward for exp in batch], dtype=torch.float32, device=self.device)
        next_states = torch.stack([exp.next_state for exp in batch]).to(self.device)
        dones = torch.tensor([exp.done for exp in batch], dtype=torch.bool, device=self.device)

        # Get current Q-values for the actions that were taken
        self.bot.network.train()
        current_q_values = self.bot.network(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Calculate target Q-values using target network
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)

        # Compute loss (Mean Squared Error)
        loss = f.mse_loss(current_q_values, target_q_values)

        # Perform gradient descent
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Increment step count
        self.step_count += 1

        # Update target network if needed
        if self.step_count % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.bot.network.state_dict())
            _logger.debug(f"Target network updated at step {self.step_count}")

        return loss.item()

    def train(
        self,
        num_episodes: int,
        save_interval: int = 100,
        save_dir: str = "models",
    ) -> None:
        """Train bot through self-play.

        Runs the complete training loop: plays episodes to collect experiences,
        performs network updates, and saves models at regular intervals.

        Args:
            num_episodes: Number of self-play episodes to run.
            save_interval: Save model every N episodes (0 to disable).
            save_dir: Directory to save model checkpoints.

        Raises:
            ValueError: If num_episodes is not positive.
        """
        if num_episodes <= 0:
            raise ValueError(f"Number of episodes must be positive, got {num_episodes}")

        # Create save directory if needed
        if save_interval > 0:
            Path(save_dir).mkdir(parents=True, exist_ok=True)

        _logger.info(f"Starting training: {num_episodes} episodes, save_interval={save_interval}")

        # Training metrics
        episode_rewards = []
        training_losses = []
        win_counts = {"white": 0, "black": 0, "draw": 0}

        for episode in range(1, num_episodes + 1):
            # Play episode and collect experiences
            episode_reward = self.play_episode()
            episode_rewards.append(episode_reward)

            # Update win statistics
            # Note: In self-play, we track the final game result
            # This is mainly for monitoring training progress
            try:
                # Create a fresh game to get the result
                # (the episode game is already over)
                game = Game(white=self.bot, black=self.bot)
                while not game.is_over():
                    legal_moves = game.legal_moves()
                    move = self.bot.choose_move(game.board, legal_moves)
                    game.make_move(move)
                result = game.result()
                win_counts[result] += 1
            except Exception:
                # If we can't complete a game for statistics, just continue
                pass

            # Perform network update if we have enough experiences
            if len(self.replay_buffer) >= self.batch_size:
                try:
                    loss = self.update_network()
                    training_losses.append(loss)
                except ValueError:
                    # Not enough experiences yet
                    pass

            # Log progress
            if episode % 10 == 0:
                avg_reward = sum(episode_rewards[-10:]) / min(10, len(episode_rewards))
                avg_loss = sum(training_losses[-10:]) / max(1, min(10, len(training_losses)))
                _logger.info(
                    f"Episode {episode}/{num_episodes}: "
                    f"avg_reward={avg_reward:.3f}, avg_loss={avg_loss:.6f}, "
                    f"buffer_size={len(self.replay_buffer)}, step={self.step_count}"
                )

            # Save model checkpoint
            if save_interval > 0 and episode % save_interval == 0:
                checkpoint_path = os.path.join(save_dir, f"dqn_checkpoint_episode_{episode}.pth")
                self.bot.save_model(checkpoint_path)
                _logger.info(f"Model saved: {checkpoint_path}")

        # Save final model
        if save_interval > 0:
            final_path = os.path.join(save_dir, "dqn_final_model.pth")
            self.bot.save_model(final_path)
            _logger.info(f"Final model saved: {final_path}")

        # Log final statistics
        total_games = sum(win_counts.values())
        if total_games > 0:
            win_rate_white = win_counts["white"] / total_games * 100
            win_rate_black = win_counts["black"] / total_games * 100
            draw_rate = win_counts["draw"] / total_games * 100
            _logger.info(
                f"Training completed: {num_episodes} episodes, "
                f"white_wins={win_rate_white:.1f}%, black_wins={win_rate_black:.1f}%, "
                f"draws={draw_rate:.1f}%, total_steps={self.step_count}"
            )
        else:
            _logger.info(f"Training completed: {num_episodes} episodes, total_steps={self.step_count}")
