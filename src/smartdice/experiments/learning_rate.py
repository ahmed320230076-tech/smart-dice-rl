"""Which learning rate is right for a game without chance, on unseen boards, with random
dice and after the board changes? Key ``learning_rate``.
"""

import random

import pandas as pd

from .. import exact
from ..board import random_board
from ..tabular import DiceGame, SoloGame, train
from .common import HELD_OUT, Config, adaptation, best_value, grade

SIZES = {50: (5, 5), 100: (8, 8), 200: (16, 16)}  # squares -> (snakes, ladders)


def held_out_board(squares: int, i: int):
    snakes, ladders = SIZES[squares]
    return random_board(
        squares, snakes, ladders, random.Random(HELD_OUT[f"learning {squares}"] + i)
    )


def _rate_boards(cfg: Config) -> pd.DataFrame:
    rows = []
    for squares in SIZES:
        if squares == 100:
            combos = [(algo, rate) for algo in ("q", "sarsa") for rate in cfg.rates]
        else:  # the other sizes only ask whether the finding holds
            combos = [("q", 0.2), ("q", 1.0)]
        for i in range(cfg.held_out):
            board = held_out_board(squares, i)
            best = best_value(board)
            # the perfect player circles on some boards: then "solved" means circling too
            perfect = grade(board, exact.value_iteration(board).argmax(1), best)["wins"]
            for algo, rate in combos:
                run = train(
                    SoloGame(board),
                    algo,
                    moves=max(cfg.held_out_checkpoints),
                    alpha=rate,
                    seed=i,
                    checkpoints=cfg.held_out_checkpoints,
                )
                for moves, policy in run.checkpoints:
                    rows.append(
                        {
                            "squares": squares,
                            "board_seed": HELD_OUT[f"learning {squares}"] + i,
                            "algorithm": {"q": "Q-learning", "sarsa": "SARSA"}[algo],
                            "rate": rate,
                            "train_moves": moves,
                            **grade(board, policy, best),
                            "perfect_wins": perfect,
                        }
                    )
        print(f"learning_rate: {squares} squares done", flush=True)
    return pd.DataFrame(rows)


def summarise_rates(boards: pd.DataFrame) -> pd.DataFrame:
    """One row per size, algorithm, rate and checkpoint, over the held-out boards."""
    keys = ["squares", "algorithm", "rate", "train_moves"]
    return (
        boards.groupby(keys, sort=False)
        .agg(
            boards=("board_seed", "nunique"),
            solved_share=("solved", "mean"),
            near_share=("near", "mean"),
            win_share=("wins", "mean"),
            perfect_win_share=("perfect_wins", "mean"),
            mean_gap=("gap", "mean"),
            median_gap=("gap", "median"),
        )
        .reset_index()
    )


def _rate_dice(cfg: Config) -> pd.DataFrame:
    """Random dice with "pass": the transitions are random, so a rate of 1 should fail."""
    actions = ("move", "pass")
    rows = []
    for i in range(cfg.dice_boards):
        seed = HELD_OUT["learning dice"] + i
        board = random_board(50, 5, 5, random.Random(seed))
        optimum = exact.solve_dice(board, actions).values[1, 0]
        for rate in cfg.rates:
            run = train(
                DiceGame(board, actions),
                "q",
                moves=max(cfg.dice_checkpoints),
                alpha=rate,
                seed=i,
                checkpoints=cfg.dice_checkpoints,
            )
            for moves, policy in run.checkpoints:
                value = exact.solve_dice(board, actions, policy=policy).values[1, 0]
                rows.append(
                    {
                        "board_seed": seed,
                        "rate": rate,
                        "train_moves": moves,
                        "value": value,
                        "optimum": optimum,
                        "share": value / optimum,
                    }
                )
    return pd.DataFrame(rows)


def learning_rate(cfg: Config) -> dict:
    boards = _rate_boards(cfg)
    dice = _rate_dice(cfg)
    print("learning_rate: random dice done", flush=True)
    pairs = pd.DataFrame(
        {"pair": seed, "rate": rate, "table": table, "episode": episode, "share": share}
        for rate in (0.2, 1.0)
        for seed in range(cfg.pairs)
        for table, curve in adaptation(seed, rate, cfg.first_episodes, cfg.after_episodes).items()
        for episode, share in curve
    )
    change = (
        pairs.groupby(["rate", "table", "episode"], sort=False)
        .agg(pairs=("pair", "nunique"), share=("share", "mean"))
        .reset_index()
    )
    dice_summary = (
        dice.groupby(["rate", "train_moves"], sort=False)
        .agg(
            boards=("board_seed", "nunique"),
            mean_share=("share", "mean"),
            median_share=("share", "median"),
            worst_share=("share", "min"),
            smallest_optimum=("optimum", "min"),
        )
        .reset_index()
    )
    return {
        "learning_rate_boards.csv": boards,
        "learning_rate.csv": summarise_rates(boards),
        "learning_rate_dice_boards.csv": dice,
        "learning_rate_dice.csv": dice_summary,
        "board_change_pairs.csv": pairs,
        "board_change.csv": change,
    }
