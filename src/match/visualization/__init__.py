"""Board visualization module for chess matches.

This module provides visualization capabilities for bot-versus-bot chess matches,
supporting multiple rendering modes (console, image, or none).

Public API:
    BoardVisualizer: Main coordinator for board visualization
    ConsoleRenderer: Terminal-based board rendering
    ImageRenderer: Image file-based board rendering (optional)
"""

from src.match.visualization.console_renderer import ConsoleRenderer
from src.match.visualization.visualizer import BoardVisualizer

__all__ = [
    "ConsoleRenderer",
    "BoardVisualizer",
]
