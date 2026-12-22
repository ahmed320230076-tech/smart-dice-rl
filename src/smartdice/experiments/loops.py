"""How often does the perfect player for a reward circle for ever instead of finishing, and
what does a trained agent do on those boards? Key ``loops``.
"""

import random

import numpy as np
import pandas as pd

from .. import exact
from ..board import BRIEF, GAMMA, STEP_COST, TRAP, Rewards, play, random_board, tables
from ..tabular import SoloGame, train
from .common import HELD_OUT, Config, walk

TIE = 1e-6


def circle_of(t, policy):
    """(squares before the circle, squares of the circle); the circle is empty if it finishes."""
    square, path = 1, []
    while square not in path:
        path.append(square)
        action = int(policy[square - 1])
        if t.done[square - 1][action]:
            return path, []
        square = t.next[square - 1][action]
    k = path.index(square)
    return path[:k], path[k:]


def jumps_text(jumps: dict) -> str:
    return ";".join(f"{a}>{b}" for a, b in sorted(jumps.items()))


def loop_board(i: int):
    return random_board(100, 8, 8, random.Random(HELD_OUT["loops"] + i))


def switch_margin(t, policy, value, loops, gamma) -> float:
    """How close the call is: the least value given up by changing one die on the played path so
    that a finishing policy circles, or a circling one finishes. NaN if no single change does.
    Zero means the two are worth the same (a tie)."""
    head, circle = circle_of(t, policy)
    least = np.nan
    changed = np.array(policy)
    for square in head + circle:
        row = square - 1
        kept = int(policy[row])
        for action in range(6):
            same = (t.next[row][action], t.done[row][action]) == (
                t.next[row][kept],
                t.done[row][kept],
            )
            if same:
                continue
            changed[row] = action
            other, other_loops = walk(t, changed, gamma)
            if other_loops != loops and not value - other >= least:
                least = value - other
        changed[row] = kept
    return least


def never_finishes(board, policy, rewards, gamma) -> bool:
    """The second method: play 5000 moves and never reach the goal."""
    return not play(board, policy, rewards=rewards, gamma=gamma, max_moves=5000).success


def _loop_cells(cfg: Config):
    for gamma in cfg.gammas:
        for bonus in cfg.bonuses:
            yield "ladder bonus", bonus, gamma, Rewards(ladder=bonus)
        yield "step cost", STEP_COST.ladder, gamma, STEP_COST


def loops(cfg: Config) -> dict:
    rows, looping = [], []
    for i in range(cfg.loop_boards):
        board = loop_board(i)
        cache = {}
        for reward_name, bonus, gamma, rewards in _loop_cells(cfg):
            if (reward_name, bonus) not in cache:
                cache[reward_name, bonus] = tables(board, rewards)
            t = cache[reward_name, bonus]
            policy = exact.value_iteration(board, rewards, gamma).argmax(1)
            value, loop = walk(t, policy, gamma)
            if loop and not never_finishes(board, policy, rewards, gamma):
                raise AssertionError(f"board {i}: a roll-out reaches the goal of a looping policy")
            rows.append(
                {
                    "board_seed": HELD_OUT["loops"] + i,
                    "reward": reward_name,
                    "bonus": bonus,
                    "gamma": gamma,
                    "loops": int(loop),
                    "switch_margin": switch_margin(t, policy, value, loop, gamma),
                }
            )
            if loop and reward_name == "ladder bonus" and bonus == 20 and gamma == GAMMA:
                looping.append(i)
        if (i + 1) % 100 == 0:
            print(f"loops: {i + 1} boards", flush=True)
    boards = pd.DataFrame(rows)
    summary = (
        boards.groupby(["reward", "bonus", "gamma"], sort=False)
        .agg(
            boards=("board_seed", "nunique"),
            never_finish=("loops", "sum"),
            share=("loops", "mean"),
            closest_call=("switch_margin", "min"),
            ties=("switch_margin", lambda m: int((m.abs() < TIE).sum())),
        )
        .reset_index()
    )
    agents, clock = _loop_agents(cfg, looping)
    return {
        "loops_boards.csv": boards,
        "loops.csv": summary,
        "loops_agents.csv": agents,
        "loops_clock.csv": clock,
        "loops_circles.csv": _circles(looping),
    }


def _loop_agents(cfg: Config, looping: list):
    """On the boards where the perfect player circles: trained agents and the clock-aware one."""
    agents, clock = [], []
    for i in looping:
        board = loop_board(i)
        fewest = exact.shortest_moves(board)[1]
        for name, rewards in (("course rewards", BRIEF), ("step cost", STEP_COST)):
            for seed in range(cfg.loop_seeds):
                run = train(
                    SoloGame(board, rewards), "q", moves=cfg.loop_moves, alpha=1.0, seed=seed
                )
                moves = exact.policy_value(board, run.policy).moves
                agents.append(
                    {
                        "board_seed": HELD_OUT["loops"] + i,
                        "reward": name,
                        "seed": seed,
                        "finishes": int(moves is not None),
                        "wins": int(moves is not None and moves <= board.max_moves),
                        "extra_moves": np.nan if moves is None else moves - fewest,
                    }
                )
        game = exact.clock_optimum(board).game
        clock.append(
            {
                "board_seed": HELD_OUT["loops"] + i,
                "wins": int(game.success),
                "moves": game.moves,
                "fewest": fewest,
                "extra_moves": game.moves - fewest if game.success else np.nan,
                "limit": board.max_moves,
            }
        )
    agent_columns = ["board_seed", "reward", "seed", "finishes", "wins", "extra_moves"]
    clock_columns = ["board_seed", "wins", "moves", "fewest", "extra_moves", "limit"]
    return (
        pd.DataFrame(agents, columns=agent_columns),
        pd.DataFrame(clock, columns=clock_columns),
    )


def _circles(looping: list) -> pd.DataFrame:
    """The circle of the perfect player on TRAP and on the first looping held-out board."""
    chosen = [("Trap", TRAP)]
    if looping:
        chosen.append((f"random board {HELD_OUT['loops'] + looping[0]}", loop_board(looping[0])))
    rows = []
    for name, board in chosen:
        t = tables(board)
        policy = exact.value_iteration(board).argmax(1)
        head, circle = circle_of(t, policy)
        no_snake = exact.value_iteration(board, Rewards(snake=-1e6)).argmax(1)
        safe = exact.policy_value(board, no_snake)
        rows.append(
            {
                "board": name,
                "squares": board.n,
                "ladders": jumps_text(board.ladders),
                "snakes": jumps_text(board.snakes),
                "lead": " ".join(map(str, head)),
                "circle": " ".join(map(str, circle)),
                "value": exact.policy_value(board, policy).value,
                "lap_reward": sum(t.reward[s - 1][int(policy[s - 1])] for s in circle),
                "no_snake_value": safe.value,
                "no_snake_moves": safe.moves,
            }
        )
    return pd.DataFrame(rows)
