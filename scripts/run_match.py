#!/usr/bin/env python3
"""Match execution script for chess bots.

This script provides a command-line interface for running matches between
different bot implementations, including single games and tournaments.

Usage:
    python scripts/run_match.py --white material --black dqn --model models/trained.pth
    python scripts/run_match.py --white positional --black mobility --tournament 100
    python scripts/run_match.py --white random --black material --depth 4 --log-moves
"""

import argparse
import logging
import sys
from pathlib import Path

from src.bots.misc.random_bot import RandomBot
from src.bots.rl.dqn_bot import DQNBot
from src.bots.simple.material_bot import MaterialBot
from src.bots.simple.mobility_bot import MobilityBot
from src.bots.simple.positional_bot import PositionalBot
from src.match.runner import MatchRunner


def setup_logging(verbose: bool = False) -> None:
    """Configure logging for match output.

    Args:
        verbose: If True, enable debug-level logging.
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def create_bot(bot_type: str, **kwargs):
    """Create a bot instance based on type and configuration.

    Args:
        bot_type: Type of bot to create ("material", "positional", "mobility", "random", "dqn").
        **kwargs: Additional configuration parameters.

    Returns:
        Bot instance of the specified type.

    Raises:
        ValueError: If bot_type is not recognized.
    """
    bot_type = bot_type.lower()

    if bot_type == "material":
        return MaterialBot(search_depth=kwargs.get("depth", 3))

    elif bot_type == "positional":
        return PositionalBot(search_depth=kwargs.get("depth", 5), time_limit_ms=kwargs.get("time_limit", 2000))

    elif bot_type == "mobility":
        return MobilityBot(search_depth=kwargs.get("depth", 3))

    elif bot_type == "random":
        return RandomBot()

    elif bot_type == "dqn":
        model_path = kwargs.get("model_path")
        if not model_path:
            raise ValueError("DQN bot requires --model parameter")

        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        return DQNBot(
            epsilon=kwargs.get("epsilon", 0.0), learning_rate=kwargs.get("learning_rate", 0.001), model_path=model_path
        )

    else:
        raise ValueError(f"Unknown bot type: {bot_type}")


def main() -> None:
    """Main match execution function."""
    parser = argparse.ArgumentParser(
        description="Run matches between chess bots", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Bot configuration
    parser.add_argument(
        "--white",
        type=str,
        required=True,
        choices=["material", "positional", "mobility", "random", "dqn"],
        help="Bot type for white player",
    )
    parser.add_argument(
        "--black",
        type=str,
        required=True,
        choices=["material", "positional", "mobility", "random", "dqn"],
        help="Bot type for black player",
    )

    # Simple bot parameters
    parser.add_argument("--white-depth", type=int, default=3, help="Search depth for white bot (simple bots only)")
    parser.add_argument("--black-depth", type=int, default=3, help="Search depth for black bot (simple bots only)")
    parser.add_argument(
        "--time-limit", type=int, default=2000, help="Time limit per move in milliseconds (positional bot only)"
    )

    # DQN bot parameters
    parser.add_argument("--white-model", type=str, help="Model file for white DQN bot")
    parser.add_argument("--black-model", type=str, help="Model file for black DQN bot")
    parser.add_argument("--white-epsilon", type=float, default=0.0, help="Exploration rate for white DQN bot")
    parser.add_argument("--black-epsilon", type=float, default=0.0, help="Exploration rate for black DQN bot")

    # Match configuration
    parser.add_argument("--tournament", type=int, help="Run tournament with N games instead of single match")
    parser.add_argument("--log-moves", action="store_true", help="Log moves in algebraic notation")
    parser.add_argument(
        "--visualization",
        type=str,
        choices=["none", "console", "image"],
        default="none",
        help="Visualization mode for board positions",
    )
    parser.add_argument("--output-dir", type=str, help="Output directory for image visualization")

    # Logging
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger("run_match")

    # Validate arguments
    if args.white_epsilon < 0.0 or args.white_epsilon > 1.0:
        logger.error(f"White epsilon must be in [0.0, 1.0], got {args.white_epsilon}")
        sys.exit(1)

    if args.black_epsilon < 0.0 or args.black_epsilon > 1.0:
        logger.error(f"Black epsilon must be in [0.0, 1.0], got {args.black_epsilon}")
        sys.exit(1)

    if args.tournament is not None and args.tournament <= 0:
        logger.error(f"Tournament size must be positive, got {args.tournament}")
        sys.exit(1)

    logger.info("Starting match execution")
    logger.info(f"White bot: {args.white}")
    logger.info(f"Black bot: {args.black}")

    if args.tournament:
        logger.info(f"Tournament mode: {args.tournament} games")
    else:
        logger.info("Single match mode")

    try:
        # Create white bot
        white_kwargs = {
            "depth": args.white_depth,
            "time_limit": args.time_limit,
            "model_path": args.white_model,
            "epsilon": args.white_epsilon,
        }
        white_bot = create_bot(args.white, **white_kwargs)
        logger.info(f"White bot created: {type(white_bot).__name__}")

        # Create black bot
        black_kwargs = {
            "depth": args.black_depth,
            "time_limit": args.time_limit,
            "model_path": args.black_model,
            "epsilon": args.black_epsilon,
        }
        black_bot = create_bot(args.black, **black_kwargs)
        logger.info(f"Black bot created: {type(black_bot).__name__}")

        # Create match runner
        match_runner = MatchRunner(
            white_bot=white_bot,
            black_bot=black_bot,
            log_moves=args.log_moves,
            visualization_mode=args.visualization,
            visualization_output_dir=args.output_dir,
        )

        logger.info("Match runner initialized")

        # Run match or tournament
        if args.tournament:
            # Tournament mode
            logger.info(f"Starting tournament: {args.tournament} games")
            results = match_runner.run_tournament(args.tournament)

            # Print results
            total_games = sum(results.values())
            white_wins = results["white_wins"]
            black_wins = results["black_wins"]
            draws = results["draws"]

            print("\n" + "=" * 50)
            print("TOURNAMENT RESULTS")
            print("=" * 50)
            print(f"Total games: {total_games}")
            print(f"White wins: {white_wins} ({white_wins / total_games * 100:.1f}%)")
            print(f"Black wins: {black_wins} ({black_wins / total_games * 100:.1f}%)")
            print(f"Draws: {draws} ({draws / total_games * 100:.1f}%)")
            print("=" * 50)

            # Determine overall winner
            if white_wins > black_wins:
                print(f"Overall winner: White ({args.white})")
            elif black_wins > white_wins:
                print(f"Overall winner: Black ({args.black})")
            else:
                print("Overall result: Tie")

        else:
            # Single match mode
            logger.info("Starting single match")
            result = match_runner.run_match()

            # Print result
            print("\n" + "=" * 30)
            print("MATCH RESULT")
            print("=" * 30)

            if result == "white":
                print(f"Winner: White ({args.white})")
            elif result == "black":
                print(f"Winner: Black ({args.black})")
            else:
                print("Result: Draw")

            print("=" * 30)

        logger.info("Match execution completed successfully")

    except KeyboardInterrupt:
        logger.info("Match execution interrupted by user")

    except Exception as e:
        logger.error(f"Match execution failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
