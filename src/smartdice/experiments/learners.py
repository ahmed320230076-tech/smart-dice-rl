"""Given the same number of moves on the three course boards, how close to the perfect
player does each learner get, and how soon? Key ``main``.
"""

import time

import numpy as np
import pandas as pd

from .. import deep, exact, rules
from ..board import BOARDS, play
from ..envs import SmartDiceEnv
from ..tabular import SoloGame, train
from .common import DEEP, NEAR, Config, best_value, grade, log_points, settled

TABULAR = {"Q-learning 0.2": ("q", 0.2), "Q-learning 1.0": ("q", 1.0), "SARSA 0.2": ("sarsa", 0.2)}


def _exact_rows(board, best) -> list[dict]:
    uniform = np.full((board.n - 1, 6), 1 / 6)
    chance, length = exact.win_chance(board, uniform)
    value = exact.stochastic_value(board, uniform)
    starts = range(2, board.n)
    rows = [
        {
            "learner": "Random",
            "gap": best - value,
            "value_share": value / best,
            "solved": 0,
            "near": int(best - value <= NEAR * best),
            "wins": chance,
            "moves": length,
            "reward": np.nan,
            "wins_other_starts": np.mean(
                [exact.win_chance(board, uniform, start=s).chance for s in starts]
            ),
        }
    ]
    for name, policy in (
        ("Furthest", rules.furthest(board)),
        ("Perfect player", exact.value_iteration(board).argmax(1)),
        ("Fewest moves", exact.fewest_moves_policy(board)),
    ):
        rows.append({"learner": name, **grade(board, policy, best), **_play_columns(board, policy)})
    return rows


def _play_columns(board, policy) -> dict:
    return {
        "reward": play(board, policy).reward,
        "wins_other_starts": np.mean(
            [play(board, policy, start=s).success for s in range(2, board.n)]
        ),
    }


def main(cfg: Config) -> dict:
    """The same number of moves for every learner, on the three course boards."""
    runs, curves, seconds = [], [], []
    for n, budget in cfg.budgets.items():
        board = BOARDS[n]
        best = best_value(board)
        points = log_points(budget, cfg.checkpoints)
        for row in _exact_rows(board, best):
            runs.append({"board": n, "seed": 0, **row})

        def record(learner, seed, policies, policy, played, took, parameters, n=n, best=best):
            board = BOARDS[n]
            graded = [(moves, grade(board, p, best)) for moves, p in policies]
            curves.extend(
                {"board": n, "learner": learner, "seed": seed, "train_moves": moves}
                | {k: g[k] for k in ("gap", "solved", "near", "wins")}
                for moves, g in graded
            )
            runs.append(
                {"board": n, "learner": learner, "seed": seed, "budget": cfg.budgets[n]}
                | {"moves_played": played, "parameters": parameters}
                | grade(board, policy, best)
                | _play_columns(board, policy)
                | {"moves_until_near": settled((m, g["near"]) for m, g in graded)}
            )
            seconds.append({"board": n, "learner": learner, "seed": seed, "seconds": took})

        for learner, (algo, rate) in TABULAR.items():
            for seed in range(cfg.seeds):
                start = time.perf_counter()
                run = train(
                    SoloGame(board), algo, moves=budget, alpha=rate, seed=seed, checkpoints=points
                )
                took = time.perf_counter() - start
                record(learner, seed, run.checkpoints, run.policy, run.moves, took, 6 * n)
            print(f"main: board {n} {learner} done", flush=True)
        for name in DEEP:
            for seed in range(cfg.deep_seeds):
                run = deep.train_drl(
                    name,
                    lambda board=board: SmartDiceEnv(board),
                    budget,
                    seed=seed,
                    checkpoints=points,
                    observations=np.arange(n),
                )
                record(
                    name,
                    seed,
                    run.checkpoints,
                    run.checkpoints[-1][1],
                    run.moves,
                    run.seconds,
                    run.parameters,
                )
                print(f"main: board {n} {name} seed {seed}: {run.seconds:.0f}s", flush=True)
    return {
        "main.csv": pd.DataFrame(runs),
        "main_curves.csv": pd.DataFrame(curves),
        "main_seconds.csv": pd.DataFrame(seconds),
    }
