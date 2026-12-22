import random

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from smartdice.board import BOARDS, STEP_COST, random_board, tables, transition
from smartdice.envs import (
    BoardViewEnv,
    DuelEnv,
    RandomDiceEnv,
    SmartDiceEnv,
    view_features,
    view_observations,
)
from smartdice.tabular import DiceGame

ENVS = {
    "SmartDice": SmartDiceEnv,
    "RandomDice": RandomDiceEnv,
    "BoardView": BoardViewEnv,
    "Duel": DuelEnv,
}


@pytest.mark.parametrize("name", ENVS)
def test_check_env_and_registration(name):
    check_env(ENVS[name](), skip_render_check=True)
    env = gym.make(f"smartdice/{name}-v0")
    assert isinstance(env.unwrapped, ENVS[name])


@pytest.mark.parametrize("rewards", [None, STEP_COST])
def test_env_equals_tables_equals_transition(rewards):
    board = BOARDS[50]
    kwargs = {} if rewards is None else {"rewards": rewards}
    env = SmartDiceEnv(board, **kwargs)
    t = tables(board, **kwargs)
    env.reset(seed=0)
    for square in range(1, board.n):
        for action in range(6):
            env.game.square, env.game.moves = square, 0
            obs, reward, done, truncated, _ = env.step(action)
            new, r, goal, _ = transition(board, square, action + 1, **kwargs)
            assert (obs + 1, reward, done, truncated) == (new, r, goal, False)
            assert (t.next[square - 1][action], t.reward[square - 1][action]) == (new, r)


@pytest.mark.parametrize("name", ENVS)
def test_truncated_at_half_the_board(name):
    env = ENVS[name]()
    env.reset(seed=0)
    limit = env.game.max_moves
    assert limit == (env.game.duel.board if name == "Duel" else env.game.board).n // 2
    for _ in range(200):
        env.reset()
        move, terminated, truncated = 0, False, False
        while not (terminated or truncated):
            _, _, terminated, truncated, _ = env.step(0)
            move += 1
        assert move <= limit and truncated == (move == limit and not terminated)
        if truncated:
            return
    pytest.fail("no game ran out of moves")


def test_random_starts():
    env = SmartDiceEnv(BOARDS[30], random_start=True)
    env.reset(seed=1)
    starts = {env.reset()[0] for _ in range(1000)}
    assert starts == set(range(29))


def test_random_dice_env_is_the_game():
    env = RandomDiceEnv(BOARDS[30], ("move", "shield"), shields=1)
    game = DiceGame(BOARDS[30], ("move", "shield"), shields=1)
    game.seed(9)
    assert env.reset(seed=9)[0] == game.reset()
    for action in [1, 0, 1, 1, 0]:
        assert env.step(action)[:4] == game.step(action)


def test_board_view_env():
    boards = [random_board(50, 5, 5, random.Random(i)) for i in range(4)]
    env = BoardViewEnv(boards, view=6)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (19,) and obs.dtype == np.float32
    seen = set()
    for _ in range(100):
        obs, _ = env.reset()
        board = env.game.board
        seen.add(boards.index(board))
        obs = env.step(2)[0]
        assert np.array_equal(obs, view_features(board, env.game.square, 6))
    assert seen == set(range(4))


def test_view_features():
    board = BOARDS[30]
    obs = view_features(board, 13, view=3)
    assert obs == pytest.approx([13 / 30, 1, 0, -9 / 12, 1, 0, 9 / 12, 1, 0, 0])
    assert view_features(board, 28, view=3)[1:].tolist() == [1, 0, 0, 1, 1, 0, 0, 0, 0]
    assert view_observations(board).shape == (30, 37)


def test_duel_env_reports_the_winner():
    env = DuelEnv(BOARDS[30], noise=0, starter="agent")
    env.reset(seed=0)
    assert env.step(0)[1:] == (-1.0, False, False, {})
    env.game.me = 29
    assert env.step(0)[1:] == (99.0, True, False, {"won": True})
    env.reset()
    env.game.other = 29
    assert env.step(0)[1:] == (-101.0, True, False, {"won": False})
