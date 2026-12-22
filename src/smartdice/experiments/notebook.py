"""Do the numbers that the course notebook printed come out again? Key ``reproduce``."""

import random

import numpy as np
import pandas as pd

from .. import exact
from ..board import BOARDS, TRAP, play, random_board
from ..tabular import SoloGame, td0, train
from .common import TEST_POOLS, Config, adaptation, make_pool


def reproduce(cfg: Config) -> dict:
    """The notebook's printed numbers, one row each."""
    rows = []

    def add(quantity, notebook, now):
        rows.append(
            {
                "quantity": quantity,
                "notebook": str(notebook),
                "now": str(now),
                "match": int(str(notebook) == str(now)),
            }
        )

    def path(squares):
        return " ".join(map(str, squares))

    for n, bfs, moves, reward, route in (
        (30, 3, 3, 140, "1 12 24 30"),
        (50, 5, 6, 158, "1 15 17 27 39 44 50"),
        (100, 9, 12, 194, "1 6 12 25 42 43 54 58 64 70 81 97 100"),
    ):
        game = play(BOARDS[n], exact.value_iteration(BOARDS[n]).argmax(1))
        add(f"board {n}: fewest moves (BFS)", bfs, exact.shortest_moves(BOARDS[n])[1])
        add(f"board {n}: moves of value iteration", moves, game.moves)
        add(f"board {n}: reward of value iteration", reward, int(game.reward))
        add(f"board {n}: path of value iteration", route, path(game.path))

    demo = train(SoloGame(BOARDS[50]), episodes=1500, seed=0, snapshots=(5, 10, 20, 40))
    stages = {**demo.snapshots, 1500: demo.q}
    printed = {
        5: "8 moves, 156, 1 2 15 20 27 39 42 45 50",
        10: "6 moves, 158, 1 15 20 27 39 45 50",
        20: "6 moves, 158, 1 15 18 27 39 45 50",
        40: "6 moves, 158, 1 15 18 27 39 44 50",
        1500: "6 moves, 158, 1 15 20 27 39 44 50",
    }
    for episodes, text in printed.items():
        game = play(BOARDS[50], stages[episodes].argmax(1))
        now = f"{game.moves} moves, {int(game.reward)}, {path(game.path)}"
        add(f"demo agent after {episodes} episodes", text, now)

    for n, length, td, value in (
        (30, 14.3, 25.3, 26.8),
        (50, 17.8, 23.0, 23.2),
        (100, 38.0, -2.8, -2.4),
    ):
        board = BOARDS[n]
        add(
            f"board {n}: expected rolls, random dice",
            length,
            round(exact.expected_length(board), 1),
        )
        add(f"board {n}: TD(0) value of square 1", td, round(float(td0(board, 6000)[0]), 1))
        add(
            f"board {n}: exact value of square 1",
            value,
            round(float(exact.solve_dice(board).values[1, 0]), 1),
        )

    curves = [adaptation(seed, 0.2, 1000, 300) for seed in range(30)]
    for label, printed_share, table, index in (
        ("right after the change, old table", 8, "old", 0),
        ("right after the change, empty table", -7, "empty", 0),
        ("after 300 episodes, old table", 88, "old", -1),
        ("after 300 episodes, empty table", 95, "empty", -1),
    ):
        now = round(100 * np.mean([c[table][index][1] for c in curves]))
        add(f"board change, % of optimum {label}", printed_share, now)

    trap = train(SoloGame(TRAP), episodes=1000, seed=0)
    add(
        "trap board: first 13 squares of the learned path",
        "1 9 16 2 9 16 2 9 16 2 9 16 2",
        path(play(TRAP, trap.policy).path[:13]),
    )
    never = 0
    for seed in range(8):
        rng = random.Random(seed)
        for _ in range(50):
            board = random_board(100, 8, 8, rng)
            never += not play(board, exact.value_iteration(board).argmax(1)).success
    add("boards of 400 whose perfect player never finishes", 18, never)
    tests = [b for seed in TEST_POOLS for b in make_pool(seed, 100)[0]]
    mean = round(float(np.mean([exact.shortest_moves(b)[1] for b in tests])), 2)
    add("mean fewest moves on the 200 unseen boards", 5.93, mean)
    return {"reproduce.csv": pd.DataFrame(rows)}
