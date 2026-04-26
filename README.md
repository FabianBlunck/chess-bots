# chess-bots

A comprehensive chess bot implementation featuring commonly used search-based algorithms with alpha-beta pruning as well as a reinforcement learning training pipeline. This project integrates with the [`chess_python`](https://github.com/FabianBlunck/chess-python) package for playing chess games.

## Features

- Alpha-beta pruning search algorithm
- Various very simple evaluate functions for chess bots
- DQN training pipeline
- Utility scripts to let two bots play each other


## Bot Types

### Simple Bots (Search-Based)

All simple bots use alpha-beta pruning with configurable search depth and different evaluation functions:

#### MaterialBot
Evaluates positions based purely on material balance using standard piece values:
- Pawn: 1 point
- Knight/Bishop: 3 points  
- Rook: 5 points
- Queen: 9 points

#### PositionalBot
Combines material evaluation with piece-square tables for positional assessment. Uses different evaluation tables for opening, middlegame, and endgame phases.

#### MobilityBot
Evaluates positions based on material plus piece mobility (number of legal moves available). Values tactical flexibility and piece activity.

#### RandomBot
Selects moves randomly from legal options.

### Reinforcement Learning Bots

#### DQNBot
Uses Deep Q-Network (DQN) to learn chess evaluation through self-play training:
- Neural network with 3+ hidden layers
- Experience replay for stable learning
- Epsilon-greedy exploration policy
- Model persistence for saving/loading trained weights

## Usage Examples

### Playing Against Bots

```bash
uv run play_gui.py --bot positional --depth 3
```

Available options:
- `--bot`: Bot type (`material`, `positional`, `mobility`, `random`)
- `--depth`: Search depth (1-10, higher = stronger but slower)
- `--color`: Your color (`white`, `black`, `random`)


### Bot vs Bot Matches

```bash
python scripts/run_match.py --white material --black positional --depth 4
```

```bash
python scripts/run_match.py --white material --black mobility --games 10 --depth 3
```

### Training DQN Bots

#### Basic Training

Train a DQN bot from scratch:

```bash
python scripts/train_dqn.py --episodes 1000 --save-interval 100
```

#### Advanced Training Options

```bash
python scripts/train_dqn.py \
    --episodes 5000 \
    --epsilon 0.9 \
    --learning-rate 0.001 \
    --batch-size 32 \
    --buffer-capacity 10000 \
    --save-interval 500 \
    --device cuda \
    --model-path models/dqn_trained.pth
```

Training parameters:
- `--episodes`: Number of self-play games (more = better but slower)
- `--epsilon`: Exploration rate (0.0-1.0, higher = more random moves)
- `--learning-rate`: Neural network learning rate
- `--batch-size`: Training batch size
- `--buffer-capacity`: Experience replay buffer size
- `--save-interval`: Save model every N episodes
- `--device`: Device to use (`auto`, `cuda`, `cpu`)
- `--model-path`: Path to save final trained model

#### Using Trained Models

Load and play with a trained DQN bot:

```bash
python play_gui.py --bot dqn --model-path models/dqn_trained.pth
```

## Requirements

- Python 3.12
- torch>=2.0.0
- numpy>=1.24.0
- chess_python @ git+https://github.com/FabianBlunck/chess-python.git

