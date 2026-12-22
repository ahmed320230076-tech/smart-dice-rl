"""What several experiments need: settings, seeds, the grading of a policy and a few boards.

Definitions used in every table:

* gap = V*(1) - V_policy(1): exact, no move limit, the course's rewards, gamma 0.95.
* solved exactly: gap below 1e-6. near: gap at most 1 % of V*(1).
* wins: the greedy policy reaches the goal within n // 2 moves.
* moves_until_near: the first checkpoint from which every later one is near; empty if never.

Every number is recomputed from seeds; nothing is typed in except the course notebook's own printed
numbers, which ``notebook`` compares against.
"""

import random
from dataclasses import dataclass, field

import numpy as np

from .. import exact
from ..board import BRIEF, GAMMA, play, random_board
from ..tabular import SoloGame, train

SOLVED = 1e-6
NEAR = 0.01
# First seed of each held-out set; board i of a set is drawn from random.Random(first + i).
# No tuning, training or notebook run uses seeds in these ranges.
HELD_OUT = {
    "learning 100": 200_000,
    "learning 50": 210_000,
    "learning 200": 220_000,
    "learning dice": 230_000,
    "loops": 300_000,
}
TRAIN_POOLS = (0, 1, 2, 3, 4)  # the notebook's seeds for the training boards
TEST_POOLS = (5, 6)  # and for the unseen test boards
DEEP = ("DQN", "A2C", "PPO")


@dataclass(frozen=True)
class Config:
    budgets: dict = field(default_factory=lambda: {30: 15_000, 50: 25_000, 100: 40_000})
    seeds: int = 20
    deep_seeds: int = 5
    checkpoints: int = 40
    rates: tuple = (0.1, 0.2, 0.5, 1.0)
    held_out: int = 200
    held_out_checkpoints: tuple = (3_000, 10_000, 30_000)
    dice_boards: int = 50
    dice_checkpoints: tuple = (3_000, 10_000, 30_000, 100_000, 300_000)
    pairs: int = 30
    first_episodes: int = 1000
    after_episodes: int = 300
    loop_boards: int = 1000
    bonuses: tuple = tuple(range(0, 41, 5))
    gammas: tuple = (0.9, 0.95, 0.99)
    loop_seeds: int = 5
    loop_moves: int = 30_000
    reward_seeds: int = 30
    reward_budgets: dict = field(default_factory=lambda: {"Board 100": 40_000, "Trap": 15_000})
    pool: int = 100
    unseen_moves: int = 150_000
    unseen_seeds: int = 3
    views: tuple = (6, 12, 24)
    duel_games: int = 60_000
    duel_seeds: int = 10
    noise_games: int = 30_000
    noise_seeds: int = 10
    pass_episodes: int = 30_000
    shield_episodes: int = 40_000
    dice_seeds: int = 10
    td_episodes: int = 6_000


def quick_config() -> Config:
    """Tiny settings that exercise every path; the numbers mean nothing."""
    return Config(
        budgets={30: 640, 50: 640, 100: 640},
        seeds=2,
        deep_seeds=1,
        checkpoints=6,
        held_out=3,
        held_out_checkpoints=(200, 600),
        dice_boards=2,
        dice_checkpoints=(200, 600),
        pairs=2,
        first_episodes=40,
        after_episodes=20,
        loop_boards=30,
        bonuses=(0, 20, 40),
        gammas=(0.95, 0.99),
        loop_seeds=1,
        loop_moves=600,
        reward_seeds=2,
        reward_budgets={"Board 100": 800, "Trap": 600},
        pool=3,
        unseen_moves=640,
        unseen_seeds=1,
        duel_games=60,
        duel_seeds=1,
        noise_games=60,
        noise_seeds=1,
        pass_episodes=60,
        shield_episodes=60,
        dice_seeds=1,
        td_episodes=60,
    )


def log_points(last: int, count: int, first: int = 100) -> list[int]:
    """About ``count`` log-spaced move counts up to ``last``, multiples of 8 (the deep methods
    play 8 games at once, so every learner can be looked at after exactly the same moves)."""
    raw = np.geomspace(min(first, last), last, count)
    return sorted({max(8, 8 * round(x / 8)) for x in raw[:-1]} | {last})


def best_value(board, rewards=BRIEF, gamma=GAMMA) -> float:
    """V*(1)."""
    return float(exact.value_iteration(board, rewards, gamma)[0].max())


def walk(t, policy, gamma=GAMMA):
    """``exact.policy_value`` from square 1 on tables built once: (value, loops for ever)."""
    square, seen, got = 1, {}, []
    while square not in seen:
        seen[square] = len(got)
        action = int(policy[square - 1])
        got.append(t.reward[square - 1][action])
        if t.done[square - 1][action]:
            return sum(gamma**i * r for i, r in enumerate(got)), False
        square = t.next[square - 1][action]
    k = seen[square]
    head = sum(gamma**i * r for i, r in enumerate(got[:k]))
    lap = sum(gamma**i * r for i, r in enumerate(got[k:]))
    return head + gamma**k * lap / (1 - gamma ** (len(got) - k)), True


def grade(board, policy, best) -> dict:
    """The graded quantities of one deterministic policy."""
    value, moves = exact.policy_value(board, policy)
    gap = best - value
    return {
        "gap": gap,
        "value_share": value / best,
        "solved": int(gap < SOLVED),
        "near": int(gap <= NEAR * best),
        "wins": int(moves is not None and moves <= board.max_moves),
        "moves": np.nan if moves is None else moves,
    }


def settled(curve):
    """First move count from which every later (moves, flag) is true; NaN if the last is not."""
    start = np.nan
    for moves, flag in curve:
        if not flag:
            start = np.nan
        elif np.isnan(start):
            start = moves
    return start


def make_pool(seed: int, k: int):
    """``k`` boards as ``exact.safe_board`` draws them, and how many boards it dropped."""
    rng, boards, dropped = random.Random(seed), [], 0
    while len(boards) < k:
        board = random_board(50, 5, 5, rng)
        if play(board, exact.value_iteration(board).argmax(1)).success:
            boards.append(board)
        else:
            dropped += 1
    return boards, dropped


def adaptation(seed, rate, first_episodes, after_episodes):
    """The notebook's board change: return (share of the optimum) on the new board while learning
    goes on with the old table and with an empty one. Returns {table: [(episode, share)]}."""
    rng = random.Random(seed)
    old, new = (exact.safe_board(50, 5, 5, rng) for _ in range(2))
    options = dict(alpha=rate, eps_start=0.2, eps_end=0.2, seed=seed)
    first = train(SoloGame(old), episodes=first_episodes, **options)
    best = play(new, exact.value_iteration(new).argmax(1)).disc
    curves = {}
    for name, q in (("old", first.q), ("empty", None)):
        run = train(
            SoloGame(new),
            episodes=after_episodes,
            q=q,
            eval_fn=lambda p: play(new, p).disc / best,
            eval_every=5,
            **options,
        )
        curves[name] = [(episode, share) for episode, _, share in run.evals]
    return curves
