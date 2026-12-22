import random

import pytest

from smartdice.board import (
    BOARDS,
    BRIEF,
    TRAP,
    Board,
    dice_outcome,
    dice_state,
    goal_reachable,
    play,
    random_board,
    reward_designs,
    tables,
    transition,
)


def test_reward_table():
    b = BOARDS[30]
    assert transition(b, 1, 1) == (2, -1, False, "normal")
    assert transition(b, 1, 2) == (12, 20, False, "ladder")
    assert transition(b, 10, 4) == (5, -20, False, "snake")
    assert transition(b, 27, 3) == (30, 100, True, "goal")


def test_overshoot_stays():
    assert transition(BOARDS[30], 29, 3) == (29, -10, False, "invalid")
    assert transition(BOARDS[30], 26, 6) == (26, -10, False, "invalid")


@pytest.mark.parametrize(
    "ladders, snakes",
    [
        ({3: 9}, {9: 2}),  # shared end point
        ({1: 9}, {}),  # square 1 taken
        ({3: 20}, {}),  # goal taken
        ({9: 3}, {}),  # ladder going down
        ({}, {3: 9}),  # snake going up
    ],
)
def test_validation(ladders, snakes):
    with pytest.raises(ValueError):
        Board("bad", 20, ladders, snakes)


def test_the_notebook_boards():
    for n, k in [(30, 3), (50, 5), (100, 8)]:
        b = BOARDS[n]
        assert (b.n, len(b.snakes), len(b.ladders), b.max_moves) == (n, k, k, n // 2)


@pytest.mark.parametrize("name", ["Initial", "Potential shaping", "Naive progress"])
def test_tables_equal_transition(name):
    rewards, bonus = reward_designs(TRAP)[name]
    t = tables(TRAP, rewards, bonus)
    for square in range(1, TRAP.n):
        for d in range(1, 7):
            new, r, done, _ = transition(TRAP, square, d, rewards)
            extra = bonus(square, new, done) if bonus else 0
            got = (
                t.next[square - 1][d - 1],
                t.reward[square - 1][d - 1],
                t.done[square - 1][d - 1],
            )
            assert got == (new, r + extra, done)


def test_reward_designs_are_the_notebook_ones():
    designs = reward_designs(TRAP, gamma=0.95)
    shaped = tables(TRAP, *designs["Potential shaping"])
    progress = tables(TRAP, *designs["Naive progress"])
    # 1 + 2 climbs the ladder 3 -> 9
    assert shaped.reward[0][1] == pytest.approx(-1 + 0.95 * 100 * 9 / 30 - 100 / 30)
    assert progress.reward[0][1] == -1 + 2 * 8
    # down the snake 18 -> 2 costs nothing extra
    assert progress.reward[16][0] == -1
    # no potential is left once the goal is reached
    assert shaped.reward[28][0] == pytest.approx(100 - 100 * 29 / 30)


def test_random_board_is_valid_and_seeded():
    boards = [random_board(100, 8, 8, random.Random(3)) for _ in range(2)]
    assert boards[0] == boards[1]
    assert (len(boards[0].ladders), len(boards[0].snakes)) == (8, 8)
    assert goal_reachable(boards[0])


def test_random_board_restricted_heads():
    b = random_board(50, 5, 5, random.Random(0), snake_heads=(35, 49))
    assert all(35 <= head <= 49 for head in b.snakes)


def test_unreachable_goal_is_detected():
    wall = Board("wall", 30, {}, {10 + i: 2 + i for i in range(6)})
    assert not goal_reachable(wall)


def test_play_stops_at_the_move_limit():
    b = BOARDS[30]
    game = play(b, [0] * 30)  # always 1: down the snake on 14 again and again
    assert not game.success and game.moves == 15 and len(game.path) == 16
    assert game.reward == sum(transition(b, s, 1)[1] for s in game.path[:-1])


def test_play_with_a_row_per_move():
    b = BOARDS[30]
    rows = [[1] * 30, [5] * 30] + [[0] * 30] * 13
    assert play(b, rows).path[:3] == [1, 12, 18]
    assert play(b, rows, rewards=BRIEF).events[:2] == ["ladder", "normal"]


def test_dice_actions():
    b = BOARDS[30]
    assert dice_outcome(b, 10, 4, 1, "move") == (5, 1, -20, False)
    assert dice_outcome(b, 10, 4, 1, "shield") == (14, 0, -1, False)
    assert dice_outcome(b, 10, 4, 0, "shield") == (5, 0, -20, False)
    assert dice_outcome(b, 10, 2, 1, "shield") == (12, 1, -1, False)
    assert dice_outcome(b, 10, 4, 1, "pass") == (10, 1, -1, False)
    states = {dice_state(s, d, k) for s in range(1, 31) for d in range(1, 7) for k in (0, 1)}
    assert states == set(range(12 * 30))
