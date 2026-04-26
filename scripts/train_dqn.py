#!/usr/bin/env python3
"""Training script for DQN chess bot.

This script provides a command-line interface for training a DQN bot through
self-play. It supports configurable training parameters, epsilon decay schedules,
and automatic model saving.

Usage:
    python scripts/train_dqn.py --episodes 1000 --epsilon 0.9 --decay-rate 0.995
    python scripts/train_dqn.py --load-model models/checkpoint.pth --episodes 500
"""

import argparse
import logging
import sys
from pathlib import Path

import torch

from src.bots.rl.dqn_bot import DQNBot
from src.bots.rl.trainer import DQNTrainer


def setup_logging(verbose: bool = False) -> None:
    """Configure logging for training output.

    Args:
        verbose: If True, enable debug-level logging.
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler("training.log")],
    )

    # Suppress chess game move logs during training - only show warnings and errors
    chess_logger = logging.getLogger("chess-python")
    chess_logger.setLevel(logging.WARNING)


def create_epsilon_decay_schedule(
    initial_epsilon: float, final_epsilon: float, decay_rate: float, num_episodes: int
) -> list[float]:
    """Create epsilon decay schedule for training.

    Args:
        initial_epsilon: Starting exploration rate.
        final_epsilon: Minimum exploration rate.
        decay_rate: Exponential decay rate per episode.
        num_episodes: Total number of training episodes.

    Returns:
        List of epsilon values for each episode.
    """
    schedule = []
    epsilon = initial_epsilon

    for episode in range(num_episodes):
        schedule.append(max(epsilon, final_epsilon))
        epsilon *= decay_rate

    return schedule


def main() -> None:
    """Main training function."""
    parser = argparse.ArgumentParser(
        description="Train a DQN chess bot through self-play", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Training parameters
    parser.add_argument("--episodes", type=int, default=1000, help="Number of training episodes")
    parser.add_argument("--epsilon", type=float, default=0.9, help="Initial exploration rate (0.0-1.0)")
    parser.add_argument("--final-epsilon", type=float, default=0.01, help="Final exploration rate (0.0-1.0)")
    parser.add_argument("--decay-rate", type=float, default=0.995, help="Epsilon decay rate per episode")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Learning rate for neural network")

    # Training configuration
    parser.add_argument("--buffer-capacity", type=int, default=10000, help="Experience replay buffer capacity")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor for future rewards")
    parser.add_argument("--target-update-freq", type=int, default=1000, help="Steps between target network updates")

    # Model management
    parser.add_argument("--load-model", type=str, help="Path to existing model to continue training")
    parser.add_argument("--save-dir", type=str, default="models", help="Directory to save trained models")
    parser.add_argument("--save-interval", type=int, default=100, help="Save model every N episodes (0 to disable)")

    # Device configuration
    parser.add_argument(
        "--device",
        type=str,
        choices=["cuda", "cpu", "auto"],
        default="auto",
        help="Device to use for training (auto detects CUDA availability)",
    )

    # Logging
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger("train_dqn")

    # Validate arguments
    if not 0.0 <= args.epsilon <= 1.0:
        logger.error(f"Initial epsilon must be in [0.0, 1.0], got {args.epsilon}")
        sys.exit(1)

    if not 0.0 <= args.final_epsilon <= 1.0:
        logger.error(f"Final epsilon must be in [0.0, 1.0], got {args.final_epsilon}")
        sys.exit(1)

    if args.final_epsilon > args.epsilon:
        logger.error("Final epsilon cannot be greater than initial epsilon")
        sys.exit(1)

    if args.episodes <= 0:
        logger.error(f"Number of episodes must be positive, got {args.episodes}")
        sys.exit(1)

    if args.learning_rate <= 0:
        logger.error(f"Learning rate must be positive, got {args.learning_rate}")
        sys.exit(1)

    # Create save directory
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    # Determine device
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    # Check CUDA availability if requested
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available, falling back to CPU")
        device = "cpu"

    logger.info("Starting DQN training")
    logger.info(f"Device: {device}")
    if device == "cuda":
        logger.info(f"CUDA device: {torch.cuda.get_device_name()}")
        logger.info(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    logger.info(f"Episodes: {args.episodes}")
    logger.info(f"Initial epsilon: {args.epsilon}")
    logger.info(f"Final epsilon: {args.final_epsilon}")
    logger.info(f"Decay rate: {args.decay_rate}")
    logger.info(f"Learning rate: {args.learning_rate}")
    logger.info(f"Save directory: {args.save_dir}")

    try:
        # Initialize DQN bot with high epsilon for exploration
        bot = DQNBot(epsilon=args.epsilon, learning_rate=args.learning_rate, model_path=args.load_model, device=device)

        if args.load_model:
            logger.info(f"Loaded existing model from: {args.load_model}")
        else:
            logger.info("Initialized new model with random weights")

        # Initialize trainer
        trainer = DQNTrainer(
            bot=bot,
            buffer_capacity=args.buffer_capacity,
            batch_size=args.batch_size,
            gamma=args.gamma,
            target_update_freq=args.target_update_freq,
        )

        logger.info("Trainer initialized successfully")

        # Create epsilon decay schedule
        epsilon_schedule = create_epsilon_decay_schedule(
            args.epsilon, args.final_epsilon, args.decay_rate, args.episodes
        )

        logger.info(f"Epsilon decay: {args.epsilon:.3f} -> {args.final_epsilon:.3f} over {args.episodes} episodes")

        # Training loop with epsilon decay
        episode_rewards = []

        for episode in range(1, args.episodes + 1):
            # Update epsilon for this episode
            current_epsilon = epsilon_schedule[episode - 1]
            bot.epsilon = current_epsilon

            # Play episode and collect experiences
            episode_reward = trainer.play_episode()
            episode_rewards.append(episode_reward)

            # Perform network update if we have enough experiences
            if len(trainer.replay_buffer) >= args.batch_size:
                loss = trainer.update_network()

                # Log progress every 10 episodes
                if episode % 10 == 0:
                    avg_reward = sum(episode_rewards[-10:]) / min(10, len(episode_rewards))
                    memory_info = ""
                    if device == "cuda" and torch.cuda.is_available():
                        allocated = torch.cuda.memory_allocated() / 1e6
                        cached = torch.cuda.memory_reserved() / 1e6
                        memory_info = f", gpu_mem={allocated:.0f}MB/{cached:.0f}MB"

                    logger.info(
                        f"Episode {episode}/{args.episodes}: "
                        f"epsilon={current_epsilon:.3f}, avg_reward={avg_reward:.3f}, "
                        f"loss={loss:.6f}, buffer_size={len(trainer.replay_buffer)}{memory_info}"
                    )

            # Save model checkpoint
            if args.save_interval > 0 and episode % args.save_interval == 0:
                checkpoint_path = Path(args.save_dir) / f"dqn_checkpoint_episode_{episode}.pth"
                bot.save_model(str(checkpoint_path))
                logger.info(f"Checkpoint saved: {checkpoint_path}")

        # Save final model
        final_path = Path(args.save_dir) / "dqn_final_model.pth"
        bot.save_model(str(final_path))
        logger.info(f"Final model saved: {final_path}")

        # Training summary
        if episode_rewards:
            avg_reward = sum(episode_rewards) / len(episode_rewards)
            final_avg = sum(episode_rewards[-100:]) / min(100, len(episode_rewards))
            logger.info("Training completed successfully!")
            logger.info(f"Average reward (all episodes): {avg_reward:.3f}")
            logger.info(f"Average reward (final 100): {final_avg:.3f}")
            logger.info(f"Total training steps: {trainer.step_count}")

            # CUDA memory cleanup
            if device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
                logger.info("CUDA memory cache cleared")

    except KeyboardInterrupt:
        logger.info("Training interrupted by user")

        # Save current model state
        if "bot" in locals():
            interrupt_path = Path(args.save_dir) / "dqn_interrupted_model.pth"
            bot.save_model(str(interrupt_path))
            logger.info(f"Model saved before exit: {interrupt_path}")

    except Exception as e:
        logger.error(f"Training failed with error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
