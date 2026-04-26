"""Board state encoder for neural network input.

This module provides utilities to encode chess board positions into
tensor representations suitable for neural network processing.
"""

import torch
from chess_python import Board, Colour
from chess_python.core.board import PieceType


class BoardEncoder:
    """Encodes Board into tensor representation for neural networks.

    Encoding scheme:
        - 12 channels for piece bitboards (6 types x 2 colours)
        - 1 channel for castling rights (4 bits encoded)
        - 1 channel for en passant square
        - 1 channel for side to move
        Total: 15 channels x 8x8 board = 960 features (flattened)
    """

    @staticmethod
    def encode(board: Board) -> torch.Tensor:
        """Encode board state to tensor.

        Args:
            board: Board to encode.

        Returns:
            Tensor of shape (960,) containing encoded state.
        """
        # Initialize 15 channels of 64 squares each
        channels = []

        # Encode 12 piece bitboards (6 types x 2 colours)
        for colour in [Colour.WHITE, Colour.BLACK]:
            for piece_type in [
                PieceType.PAWN,
                PieceType.KNIGHT,
                PieceType.BISHOP,
                PieceType.ROOK,
                PieceType.QUEEN,
                PieceType.KING,
            ]:
                bitboard = board.pieces(colour, piece_type)
                channel = BoardEncoder._bitboard_to_channel(bitboard)
                channels.append(channel)

        # Encode castling rights (4 bits: K, Q, k, q)
        castling_channel = torch.zeros(64, dtype=torch.float32)
        castling_rights = board.castling_rights
        # Spread castling rights across the channel
        # bit3=K, bit2=Q, bit1=k, bit0=q
        if castling_rights & 0b1000:  # White kingside
            castling_channel[:16] = 1.0
        if castling_rights & 0b0100:  # White queenside
            castling_channel[16:32] = 1.0
        if castling_rights & 0b0010:  # Black kingside
            castling_channel[32:48] = 1.0
        if castling_rights & 0b0001:  # Black queenside
            castling_channel[48:64] = 1.0
        channels.append(castling_channel)

        # Encode en passant square
        ep_channel = torch.zeros(64, dtype=torch.float32)
        if board.ep_square is not None:
            ep_channel[board.ep_square] = 1.0
        channels.append(ep_channel)

        # Encode side to move
        side_channel = torch.zeros(64, dtype=torch.float32)
        if board.side_to_move == Colour.WHITE:
            side_channel[:] = 1.0
        # Black = all zeros
        channels.append(side_channel)

        # Stack all channels and flatten
        tensor = torch.stack(channels)  # Shape: (15, 64)
        return tensor.flatten()  # Shape: (960,)

    @staticmethod
    def _bitboard_to_channel(bitboard: int) -> torch.Tensor:
        """Convert a bitboard to a 64-element tensor channel.

        Args:
            bitboard: 64-bit integer representing piece positions.

        Returns:
            Tensor of shape (64,) with 1.0 at occupied squares, 0.0 elsewhere.
        """
        channel = torch.zeros(64, dtype=torch.float32)
        for sq in range(64):
            if bitboard & (1 << sq):
                channel[sq] = 1.0
        return channel

    @staticmethod
    def get_input_size() -> int:
        """Return size of encoded representation.

        Returns:
            960 (15 channels x 64 squares).
        """
        return 960
