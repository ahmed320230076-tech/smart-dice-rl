"""Numbers printed by the course notebook that only need the core."""

import random

import numpy as np
import pytest

from smartdice import exact
from smartdice.board import BOARDS, TRAP, play, random_board
from smartdice.tabular import SoloGame, td0, train

pytestmark = pytest.mark.reproduction


@pytest.mark.parametrize(
    "n, bfs, moves, reward, path",
    [
        (30, 3, 3, 140, [1, 12, 24, 30]),
        (50, 5, 6, 158, [1, 15, 17, 27, 39, 44, 50]),
        (100, 9, 12, 194, [1, 6, 12, 25, 42, 43, 54, 58, 64, 70, 81, 97, 100]),
    ],
)
def test_bfs_and_value_iteration(n, bfs, moves, reward, path):
    board = BOARDS[n]
    game = play(board, exact.value_iteration(board).argmax(1))
    assert exact.shortest_moves(board)[1] == bfs
    assert (game.moves, game.reward, game.path) == (moves, reward, path)


def test_demo_stages():
    run = train(SoloGame(BOARDS[50]), episodes=1500, seed=0, snapshots=(5, 10, 20, 40))
    stages = {**run.snapshots, 1500: run.q}
    got = {}
    for episodes, q in stages.items():
        game = play(BOARDS[50], q.argmax(1))
        got[episodes] = (game.success, game.moves, game.reward, game.path)
    assert got == {
        5: (True, 8, 156, [1, 2, 15, 20, 27, 39, 42, 45, 50]),
        10: (True, 6, 158, [1, 15, 20, 27, 39, 45, 50]),
        20: (True, 6, 158, [1, 15, 18, 27, 39, 45, 50]),
        40: (True, 6, 158, [1, 15, 18, 27, 39, 44, 50]),
        1500: (True, 6, 158, [1, 15, 20, 27, 39, 44, 50]),
    }


@pytest.mark.parametrize(
    "n, length, td, value",
    [(30, 14.3, 25.3, 26.8), (50, 17.8, 23.0, 23.2), (100, 38.0, -2.8, -2.4)],
)
def test_random_dice(n, length, td, value):
    board = BOARDS[n]
    assert round(exact.expected_length(board), 1) == length
    assert round(td0(board, 6000)[0], 1) == td
    assert round(exact.solve_dice(board).values[1, 0], 1) == value


def adaptation(seed):
    """Return as a share of the optimum after a board change: old table and empty table."""
    rng = random.Random(seed)
    old, new = (exact.safe_board(50, 5, 5, rng) for _ in range(2))
    options = dict(eps_start=0.2, eps_end=0.2, seed=seed)
    first = train(SoloGame(old), episodes=1000, **options)
    best = play(new, exact.value_iteration(new).argmax(1)).disc
    curves = [
        train(
            SoloGame(new),
            episodes=300,
            q=q,
            eval_fn=lambda p: play(new, p).disc / best,
            eval_every=5,
            **options,
        ).evals
        for q in (first.q, None)
    ]
    return [[share for _, _, share in curve] for curve in curves]


def test_adaptation():
    warm, cold = np.array([adaptation(s) for s in range(30)]).transpose(1, 0, 2)
    got = [round(100 * c[:, i].mean()) for i in (0, -1) for c in (warm, cold)]
    assert got == [8, -7, 88, 95]


def test_trap_path():
    run = train(SoloGame(TRAP), episodes=1000, seed=0)
    assert play(TRAP, run.policy).path[:13] == [1, 9, 16, 2, 9, 16, 2, 9, 16, 2, 9, 16, 2]
    assert not play(TRAP, exact.value_iteration(TRAP).argmax(1)).success


def test_looping_random_boards():
    never = 0
    for seed in range(8):
        rng = random.Random(seed)
        for _ in range(50):
            board = random_board(100, 8, 8, rng)
            never += not play(board, exact.value_iteration(board).argmax(1)).success
    assert never == 18


def test_mean_shortest_route_on_the_unseen_boards():
    test_boards = []
    for seed in (5, 6):
        rng = random.Random(seed)
        test_boards += [exact.safe_board(50, 5, 5, rng) for _ in range(100)]
    assert round(np.mean([exact.shortest_moves(b)[1] for b in test_boards]), 2) == 5.93
