"""Which of the notebook's five reward designs teaches a short route, judged by moves to the
goal? Key ``rewards``.
"""

import numpy as np
import pandas as pd

from .. import exact
from ..board import BOARDS, GAMMA, TRAP, reward_designs, tables
from ..tabular import SoloGame, train
from .common import Config, log_points, settled


def optimal_policy(board, rewards, bonus=None, gamma=GAMMA) -> np.ndarray:
    """Value iteration that also takes a shaping bonus (``exact.value_iteration`` does not)."""
    t = tables(board, rewards, bonus)
    nxt, reward, done = np.array(t.next) - 1, np.array(t.reward, float), np.array(t.done)
    value = np.zeros(board.n)
    while True:
        q = reward + gamma * ~done * value[nxt]
        if np.abs(q.max(1) - value[:-1]).max() < 1e-10:
            return np.append(q.argmax(1), 0)
        value[:-1] = q.max(1)


def rewards(cfg: Config) -> dict:
    """The notebook's five reward designs, all judged by the same yardstick: moves to the goal."""
    runs, exact_rows = [], []
    for board_name, board in (("Board 100", BOARDS[100]), ("Trap", TRAP)):
        fewest = exact.shortest_moves(board)[1]
        budget = cfg.reward_budgets[board_name]
        points = log_points(budget, 2 * cfg.checkpoints)
        for design, (scheme, bonus) in reward_designs(board).items():
            moves = exact.policy_value(board, optimal_policy(board, scheme, bonus)).moves
            exact_rows.append(
                {
                    "board": board_name,
                    "design": design,
                    "finishes": int(moves is not None),
                    "moves": np.nan if moves is None else moves,
                    "fewest": fewest,
                }
            )
            for rate in (0.2, 1.0):
                for seed in range(cfg.reward_seeds):
                    run = train(
                        SoloGame(board, scheme, bonus=bonus),
                        "q",
                        moves=budget,
                        alpha=rate,
                        seed=seed,
                        checkpoints=points,
                    )
                    lengths = [(m, exact.policy_value(board, p).moves) for m, p in run.checkpoints]
                    last = lengths[-1][1]
                    wins = last is not None and last <= board.max_moves
                    runs.append(
                        {
                            "board": board_name,
                            "design": design,
                            "rate": rate,
                            "seed": seed,
                            "budget": budget,
                            "wins": int(wins),
                            "moves": last if wins else np.nan,
                            "shortest": int(last == fewest),
                            "moves_until_shortest": settled((m, v == fewest) for m, v in lengths),
                            # the notebook's target: within 3 moves of the fewest
                            "moves_until_within_3": settled(
                                (m, v is not None and v <= fewest + 3) for m, v in lengths
                            ),
                        }
                    )
            print(f"rewards: {board_name}, {design} done", flush=True)
    runs = pd.DataFrame(runs)
    return {
        "rewards_runs.csv": runs,
        "rewards.csv": summarise_rewards(runs),
        "rewards_exact.csv": pd.DataFrame(exact_rows),
    }


def summarise_rewards(runs: pd.DataFrame) -> pd.DataFrame:
    """``median_until`` counts a run that never settles as infinitely late (empty if most)."""
    rows = []
    for (board, design, rate), g in runs.groupby(["board", "design", "rate"], sort=False):
        until = np.median(g.moves_until_shortest.fillna(np.inf))
        near = np.median(g.moves_until_within_3.fillna(np.inf))
        rows.append(
            {
                "board": board,
                "design": design,
                "rate": rate,
                "seeds": len(g),
                "win_share": g.wins.mean(),
                "mean_moves": g.moves.mean(),
                "shortest_share": g.shortest.mean(),
                "settled_share": g.moves_until_shortest.notna().mean(),
                "median_until": until if np.isfinite(until) else np.nan,
                "median_until_within_3": near if np.isfinite(near) else np.nan,
            }
        )
    return pd.DataFrame(rows)
