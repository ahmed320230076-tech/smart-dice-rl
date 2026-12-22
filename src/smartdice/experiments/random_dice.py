"""With the die rolled at random, what are passing and a shield worth, and how good is TD(0)'s
estimate? Key ``random_dice``.
"""

import numpy as np
import pandas as pd

from .. import exact
from ..board import BOARDS, dice_state
from ..tabular import DiceGame, td0, train
from .common import Config

DICE_VARIANTS = {
    "move only": (("move",), 0),
    "may pass": (("move", "pass"), 0),
    "one shield": (("move", "shield"), 1),
}


def _fixed_dice_policies(board, variant) -> dict:
    zeros = np.zeros(board.n * 12, int)
    if variant == "move only":
        return {"No decision": zeros}
    if variant == "may pass":
        avoid = zeros.copy()
        for head in board.snakes:
            for roll in range(1, 7):
                if head - roll >= 1:
                    for shields in (0, 1):
                        avoid[dice_state(head - roll, roll, shields)] = 1
        return {"Never pass": zeros, "Pass when a snake is rolled": avoid}
    return {"Shield never used": zeros, "Shield on the first snake": np.ones(board.n * 12, int)}


def accepted_snakes(board, policy) -> str:
    """Snakes on whose head the policy goes down although it still has the shield."""
    heads = [
        h
        for h in sorted(board.snakes)
        if not any(policy[dice_state(h - d, d, 1)] for d in range(1, 7) if h - d >= 1)
    ]
    return " ".join(map(str, heads))


def random_dice(cfg: Config) -> dict:
    rows, td_rows = [], []
    episodes = {"may pass": cfg.pass_episodes, "one shield": cfg.shield_episodes}
    for n, board in BOARDS.items():
        for variant, (actions, shields) in DICE_VARIANTS.items():

            def add(
                name,
                seed,
                policy,
                board=board,
                n=n,
                variant=variant,
                actions=actions,
                shields=shields,
            ):
                value = exact.solve_dice(board, actions, policy=policy).values[1, shields]
                chance, moves = exact.dice_win_chance(board, policy, actions, shields)
                rows.append(
                    {"board": n, "variant": variant, "policy": name, "seed": seed}
                    | {"value": value, "win": chance, "moves": moves}
                    | {
                        "accepts": accepted_snakes(board, policy)
                        if variant == "one shield" and name in ("Q-learning", "Exact optimum")
                        else ""
                    }
                )

            for name, policy in _fixed_dice_policies(board, variant).items():
                add(name, 0, policy)
            if len(actions) > 1:
                for seed in range(cfg.dice_seeds):
                    run = train(
                        DiceGame(board, actions, shields),
                        "q",
                        episodes=episodes[variant],
                        alpha=0.05,
                        seed=seed,
                    )
                    add("Q-learning", seed, run.policy)
                add("Exact optimum", 0, exact.solve_dice(board, actions).policy)
        true = exact.solve_dice(board).values[1, 0]
        for seed in range(cfg.dice_seeds):
            value = td0(board, cfg.td_episodes, seed=seed)[0]
            td_rows.append({"board": n, "seed": seed, "td_value": value, "exact_value": true})
        print(f"random_dice: board {n} done", flush=True)
    return {"random_dice.csv": pd.DataFrame(rows), "td.csv": pd.DataFrame(td_rows)}
