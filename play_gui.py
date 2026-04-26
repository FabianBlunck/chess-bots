"""Interactive pygame GUI for playing chess against bots.

This script provides a flexible interface for playing against different bots
with configurable difficulty levels and color selection.
"""

import argparse
import logging
import random
import sys

import pygame
from chess_python.interface.gui import GUIHumanPlayer, run_gui

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def create_bot(bot_type: str, depth: int):
    """Create a bot instance based on type and depth.

    Args:
        bot_type: Type of bot ("positional", "material", etc.).
        depth: Search depth for the bot.

    Returns:
        Bot instance.
    """
    if bot_type == "positional":
        from src.bots.simple.positional_bot import PositionalBot

        return PositionalBot(search_depth=depth)
    elif bot_type == "material":
        from src.bots.simple.material_bot import MaterialBot

        return MaterialBot(search_depth=depth)
    elif bot_type == "mobility":
        from src.bots.simple.mobility_bot import MobilityBot

        return MobilityBot(search_depth=depth)
    elif bot_type == "random":
        from src.bots.misc.random_bot import RandomBot

        return RandomBot()
    else:
        raise ValueError(f"Unknown bot type: {bot_type}")


def main() -> None:
    """Run human vs bot match with pygame GUI."""
    parser = argparse.ArgumentParser(description="Play chess against a bot using pygame GUI")
    parser.add_argument(
        "--bot",
        type=str,
        default="positional",
        choices=["positional", "material", "random", "mobility"],
        help="Bot type to play against (default: positional)",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=3,
        help="Search depth for the bot (default: 3)",
    )
    parser.add_argument(
        "--color",
        type=str,
        default="random",
        choices=["white", "black", "random"],
        help="Your color (default: random)",
    )
    parser.add_argument(
        "--bot-delay",
        type=int,
        default=100,
        help="Delay in milliseconds between bot moves (default: 100)",
    )

    args = parser.parse_args()

    # Initialize pygame and create screen
    pygame.init()
    screen = pygame.display.set_mode((640, 640))

    # Create bot
    try:
        bot = create_bot(args.bot, args.depth)
        logger.info(f"Created {args.bot} bot with depth {args.depth}")
    except Exception as e:
        logger.error(f"Failed to create bot: {e}")
        sys.exit(1)

    # Create GUI human player
    human = GUIHumanPlayer(screen)

    # Determine colors
    human_is_white = random.choice([True, False]) if args.color == "random" else args.color == "white"

    if human_is_white:
        white_player = human
        black_player = bot
        color_msg = "WHITE"
    else:
        white_player = bot
        black_player = human
        color_msg = "BLACK"

    logger.info(f"You are playing as {color_msg}")

    # Run the GUI
    try:
        run_gui(white=white_player, black=black_player, move_delay_ms=args.bot_delay)
        logger.info("Game ended")
    except SystemExit:
        logger.info("Game closed by user")
    except Exception as e:
        logger.error(f"Error during game: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
