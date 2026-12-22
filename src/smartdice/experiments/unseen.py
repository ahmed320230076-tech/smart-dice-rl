"""What can a player trained on some boards do on boards nobody has seen? Key ``unseen``."""

import numpy as np
import pandas as pd

from .. import deep, exact, rules
from ..board import GAMMA, play, tables
from ..envs import BoardViewEnv, view_observations
from ..tabular import ChangingBoardsGame, SoloGame, train
from .common import DEEP, TEST_POOLS, TRAIN_POOLS, Config, make_pool


def limited_value(board, probs, gamma=GAMMA) -> float:
    """Expected discounted return within the move limit (backward induction), for any policy."""
    t = tables(board)
    nxt, reward, done = np.array(t.next) - 1, np.array(t.reward, float), np.array(t.done)
    value = np.zeros(board.n)
    for _ in range(board.max_moves):
        value[:-1] = (probs * (reward + gamma * ~done * value[nxt])).sum(1)
    return float(value[0])


def unseen(cfg: Config) -> dict:
    """Train on 500 boards, test on 200 boards nobody has seen."""
    pools, train_boards, test_boards = [], [], []
    for seed in (*TRAIN_POOLS, *TEST_POOLS):
        boards, dropped = make_pool(seed, cfg.pool)
        role = "train" if seed in TRAIN_POOLS else "test"
        (train_boards if role == "train" else test_boards).extend(boards)
        pools.append({"pool_seed": seed, "role": role, "boards": len(boards), "dropped": dropped})
    best = [exact.value_iteration(b) for b in test_boards]
    perfect = [q.argmax(1) for q in best]
    best_disc = [play(b, p).disc for b, p in zip(test_boards, perfect)]
    rows, seconds = [], []

    def score(agent, view, seed, policies):
        for i, (b, p) in enumerate(zip(test_boards, policies)):
            game = play(b, p)
            rows.append(
                {
                    "agent": agent,
                    "view": view,
                    "seed": seed,
                    "board": i,
                    "wins": int(game.success),
                    "moves": game.moves,
                    "disc": game.disc,
                    "disc_best": best_disc[i],
                    "gap": best[i][0].max() - exact.policy_value(b, p).value,
                }
            )

    uniform = np.full((49, 6), 1 / 6)
    for i, b in enumerate(test_boards):
        chance, length = exact.win_chance(b, uniform)
        rows.append(
            {
                "agent": "Random",
                "view": np.nan,
                "seed": 0,
                "board": i,
                "wins": chance,
                "moves": length,
                "disc": limited_value(b, uniform),
                "disc_best": best_disc[i],
                "gap": best[i][0].max() - exact.stochastic_value(b, uniform),
            }
        )
    score("Furthest", 6, 0, [rules.furthest(b) for b in test_boards])
    for view in cfg.views:
        planner = rules.ViewPlanner(train_boards, view)
        score(f"Planner, view {view}", view, 0, [planner.policy(b) for b in test_boards])
        print(f"unseen: planner view {view} done", flush=True)
    for seed in range(cfg.unseen_seeds):
        for agent, game in (
            ("Table, one board", SoloGame(train_boards[0])),
            ("Table, changing boards", ChangingBoardsGame(train_boards)),
        ):
            policy = train(game, "q", moves=cfg.unseen_moves, seed=seed).policy
            score(agent, np.nan, seed, [policy] * len(test_boards))
    networks = [(name, 12) for name in DEEP] + [("PPO", view) for view in cfg.views if view != 12]
    for name, view in networks:
        for seed in range(cfg.unseen_seeds):
            run = deep.train_drl(
                name,
                lambda view=view: BoardViewEnv(train_boards, view),
                cfg.unseen_moves,
                seed=seed,
            )
            policies = [
                deep.greedy_actions(run.model, view_observations(b, view)) for b in test_boards
            ]
            score(f"{name}, view {view}", view, seed, policies)
            seconds.append({"agent": f"{name}, view {view}", "seed": seed, "seconds": run.seconds})
            print(f"unseen: {name} view {view} seed {seed}: {run.seconds:.0f}s", flush=True)
    score("Perfect player", np.nan, 0, perfect)
    boards = pd.DataFrame(rows)
    return {
        "unseen_boards.csv": boards,
        "unseen.csv": summarise_unseen(boards),
        "unseen_paired.csv": paired_to_furthest(boards),
        "unseen_pools.csv": pd.DataFrame(pools),
        "unseen_seconds.csv": pd.DataFrame(seconds),
    }


def summarise_unseen(boards: pd.DataFrame) -> pd.DataFrame:
    """Per agent and seed. ``share`` is the notebook's: mean return / mean optimal return.
    ``better`` and ``worse`` count the boards where the agent beats or loses to ``furthest``."""
    rule = boards[boards.agent == "Furthest"].set_index("board").disc
    rows = []
    for (agent, seed), g in boards.groupby(["agent", "seed"], sort=False):
        diff = g.set_index("board").disc - rule
        rows.append(
            {
                "agent": agent,
                "view": g.view.iloc[0],
                "seed": seed,
                "boards": len(g),
                "share": g.disc.mean() / g.disc_best.mean(),
                "mean_gap": g.gap.mean(),
                "win_share": g.wins.mean(),
                "mean_moves": g.moves.mean(),
                "better_than_furthest": int((diff > 1e-9).sum()),
                "worse_than_furthest": int((diff < -1e-9).sum()),
            }
        )
    return pd.DataFrame(rows)


def paired_to_furthest(boards: pd.DataFrame, resamples: int = 10_000, seed: int = 0):
    """Per player that learned from the training boards: its return minus ``furthest``'s on the
    same board (mean over seeds), in points of the optimum, with a 95 % bootstrap interval over
    boards. The interval does not cover the luck of training."""
    per_board = boards.groupby(["agent", "board"])[["disc", "disc_best"]].mean()
    rule = per_board.loc["Furthest"]
    best = rule.disc_best.to_numpy()
    draws = np.random.default_rng(seed).integers(len(best), size=(resamples, len(best)))
    rows = []
    for agent in boards.agent.unique():
        if agent in ("Random", "Furthest", "Perfect player"):
            continue
        diff = (per_board.loc[agent].disc - rule.disc).to_numpy()
        resampled = 100 * diff[draws].sum(1) / best[draws].sum(1)
        low, high = np.quantile(resampled, [0.025, 0.975])
        point = 100 * diff.sum() / best.sum()
        rows.append({"agent": agent, "difference": point, "low": low, "high": high})
    return pd.DataFrame(rows)
