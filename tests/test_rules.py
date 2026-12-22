import random

import numpy as np
import pytest

from smartdice import exact
from smartdice.board import BOARDS, Board, random_board, transition
from smartdice.rules import ViewPlanner, furthest


def boards(n, count, seed):
    rng = random.Random(seed)
    return [random_board(n, 5, 5, rng) for _ in range(count)]


def test_furthest():
    for board in BOARDS.values():
        policy = furthest(board)
        for square in range(1, board.n):
            landings = [transition(board, square, d)[0] for d in range(1, 7)]
            assert landings[policy[square - 1]] == max(landings)
            assert policy[square - 1] == landings.index(max(landings))


def test_planner_that_sees_everything_is_perfect():
    """Without snakes nothing ever leads out of sight."""
    planner = ViewPlanner(boards(50, 5, 0), view=50)
    rng = random.Random(1)
    for board in (random_board(50, 0, 6, rng) for _ in range(20)):
        assert abs(exact.gap(board, planner.policy(board))) < 1e-8


def test_planner_does_not_overrate_the_squares_behind():
    board = Board("back", 30, {}, {12: 2})
    rich = [Board("rich", 30, {3: 29}, {})]  # square 2 looks splendid on this training board
    # rolling 1 on square 11 leads down the snake to 2, where the training board has a ladder
    assert ViewPlanner(rich, view=6).action(board, 11) != 0


def test_planner_prior_is_the_mean_training_value():
    train = boards(50, 4, 0)
    planner = ViewPlanner(train)
    mean = sum(exact.value_iteration(b).max(1) for b in train) / 4
    assert planner.outside == pytest.approx(mean)


def test_planner_with_no_view_follows_the_prior():
    planner = ViewPlanner(boards(50, 20, 0), view=0)
    board = BOARDS[50]
    for square in range(1, 44):
        scores = [-1 + 0.95 * planner.outside[square + d - 1] for d in range(1, 7)]
        assert planner.action(board, square) == int(np.argmax(scores))
    assert planner.action(board, 46) == 3  # the goal is known by the rules


def test_planner_cannot_see_past_its_view():
    planner = ViewPlanner(boards(50, 20, 0), view=12)
    near = Board("a", 50, {3: 15}, {10: 2})
    far = Board("b", 50, {3: 15, 20: 45}, {10: 2, 30: 4, 48: 21})
    for square in range(1, 8):
        assert planner.action(near, square) == planner.action(far, square)
    assert any(planner.action(near, s) != planner.action(far, s) for s in range(8, 30))


def test_wider_views_plan_better():
    rng = random.Random(0)
    train = [exact.safe_board(50, 5, 5, rng) for _ in range(100)]
    test = [exact.safe_board(50, 5, 5, rng) for _ in range(40)]
    best = [exact.value_iteration(b)[0].max() for b in test]

    def mean_gap(view):
        planner = ViewPlanner(train, view)
        return np.mean([exact.gap(b, planner.policy(b), best=v) for b, v in zip(test, best)])

    assert mean_gap(24) < mean_gap(12) < mean_gap(6)
    assert mean_gap(24) < 1


def test_planner_wants_one_board_size():
    with pytest.raises(ValueError):
        ViewPlanner([BOARDS[30], BOARDS[50]])
    with pytest.raises(ValueError):
        ViewPlanner([BOARDS[30]]).policy(BOARDS[50])
