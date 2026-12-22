"""If 40 % of the dice stay random for ever, what do Q-learning and SARSA learn? Key
``noise``.
"""

import pandas as pd

from .. import exact
from ..board import BOARDS
from ..tabular import SoloGame, train
from .common import Config, best_value

NOISY = {"Q-learning 0.1": ("q", 0.1), "Q-learning 1.0": ("q", 1.0), "SARSA 0.1": ("sarsa", 0.1)}
NOISE = 0.4


def noise(cfg: Config) -> dict:
    """40 % of the dice stay random for ever: exact values with and without the noise."""
    rows, differ = [], []
    for n, board in BOARDS.items():
        best_clean = best_value(board)
        noisy_best = exact.noisy_optimum(board, NOISE).argmax(1)
        best_noisy = exact.stochastic_value(board, exact.noisy_probs(noisy_best, NOISE))
        for seed in range(cfg.noise_seeds):
            policies = {}
            for learner, (algo, rate) in NOISY.items():
                run = train(
                    SoloGame(board, random_start=True),
                    algo,
                    episodes=cfg.noise_games,
                    alpha=rate,
                    eps_start=NOISE,
                    eps_end=NOISE,
                    seed=seed,
                )
                policies[learner] = run.policy
                rows.append(
                    {
                        "board": n,
                        "learner": learner,
                        "seed": seed,
                        "clean": exact.policy_value(board, run.policy).value,
                        "noisy": exact.stochastic_value(
                            board, exact.noisy_probs(run.policy, NOISE)
                        ),
                        "best_clean": best_clean,
                        "best_noisy": best_noisy,
                    }
                )
            different = policies["Q-learning 0.1"][:-1] != policies["SARSA 0.1"][:-1]
            differ.append({"board": n, "seed": seed, "squares_differ": int(different.sum())})
        print(f"noise: board {n} done", flush=True)
    return {"noise.csv": pd.DataFrame(rows), "noise_differ.csv": pd.DataFrame(differ)}
