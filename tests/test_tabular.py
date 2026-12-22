import random

import numpy as np
import pytest

from smartdice import exact
from smartdice.board import BOARDS, TRAP, random_board, transition
from smartdice.tabular import (
    ChangingBoardsGame,
    DiceGame,
    SoloGame,
    epsilon_greedy,
    greedy_policy,
    td0,
    train,
)


def reference(board, algo, episodes, alpha, gamma, seed):
    """The notebook's loop written again, directly on transition()."""
    rng = random.Random(seed)
    q = [[0.0] * 6 for _ in range(board.n)]
    for episode in range(episodes):
        eps = max(0.05, 1 - 0.95 * episode / (0.6 * episodes))
        square, moves, done = 1, 0, False
        action = epsilon_greedy(q[0], eps, rng)
        while not done and moves < board.n // 2:
            new, r, done, _ = transition(board, square, action + 1)
            following = epsilon_greedy(q[new - 1], eps, rng)
            if not done:
                r += gamma * (max(q[new - 1]) if algo == "q" else q[new - 1][following])
            q[square - 1][action] += alpha * (r - q[square - 1][action])
            square, action, moves = new, following, moves + 1
    return np.array(q)


@pytest.mark.parametrize("algo", ["q", "sarsa"])
@pytest.mark.parametrize("alpha, gamma", [(0.2, 0.95), (0.7, 0.6)])
def test_updates_against_a_second_implementation(algo, alpha, gamma):
    board = BOARDS[50]
    run = train(SoloGame(board), algo, episodes=80, alpha=alpha, gamma=gamma, seed=4)
    assert np.array_equal(run.q, reference(board, algo, 80, alpha, gamma, 4))


def test_first_update_uses_the_learning_rate():
    for alpha in (0.0, 0.25, 1.0):
        run = train(SoloGame(BOARDS[30]), moves=1, alpha=alpha)
        rewards = [transition(BOARDS[30], 1, d)[1] for d in range(1, 7)]
        assert np.abs(run.q).sum() in [abs(alpha * r) for r in rewards]


@pytest.mark.parametrize("n", [30, 50, 100])
def test_q_learning_with_rate_one_becomes_perfect(n):
    run = train(SoloGame(BOARDS[n]), moves=30_000, alpha=1.0)
    assert exact.gap(BOARDS[n], run.policy) < 1e-6


def test_same_seed_same_run():
    game = SoloGame(BOARDS[100])
    a, b, c = (train(game, moves=2000, seed=s) for s in (1, 1, 2))
    assert np.array_equal(a.q, b.q) and np.array_equal(a.log, b.log)
    assert not np.array_equal(a.q, c.q)


def test_move_budget_is_exact():
    run = train(SoloGame(BOARDS[100]), moves=1234)
    assert run.moves == 1234
    assert run.log[:, 1].sum() <= 1234 < run.log[:, 1].sum() + BOARDS[100].max_moves


def test_episode_budget():
    run = train(SoloGame(BOARDS[30]), episodes=25)
    assert len(run.log) == 25 and run.moves == run.log[:, 1].sum()
    assert np.all(run.log[:, 1] <= 15)


def test_watching_a_run_does_not_change_it():
    game = SoloGame(BOARDS[50])
    plain = train(game, moves=3000, seed=3)
    watched = train(
        game,
        moves=3000,
        seed=3,
        checkpoints=[3000, 0, 500, 500, 9999],
        snapshots=[0, 7],
        eval_fn=lambda p: exact.gap(BOARDS[50], p),
        eval_every=50,
    )
    assert np.array_equal(plain.q, watched.q)
    assert [m for m, _ in watched.checkpoints] == [0, 500, 3000]
    assert np.array_equal(watched.checkpoints[-1][1], watched.policy)
    half = train(game, moves=500, seed=3, decay_frac=0.6 * 3000 / 500)
    assert np.array_equal(watched.checkpoints[1][1], half.policy)
    assert set(watched.snapshots) == {0, 7} and not watched.snapshots[0].any()
    assert [e for e, _, _ in watched.evals[:3]] == [0, 50, 100]
    assert watched.evals[-1][1] == 3000


def test_a_starting_table_is_copied():
    first = train(SoloGame(BOARDS[30]), episodes=100)
    before = first.q.copy()
    second = train(SoloGame(BOARDS[30]), episodes=1, q=first.q, eps_start=0)
    assert np.array_equal(first.q, before)
    assert np.count_nonzero(second.q) >= np.count_nonzero(before)


def test_bad_arguments():
    game = SoloGame(BOARDS[30])
    with pytest.raises(ValueError):
        train(game)
    with pytest.raises(ValueError):
        train(game, moves=10, episodes=10)
    with pytest.raises(ValueError):
        train(game, "expected sarsa", moves=10)
    with pytest.raises(ValueError):
        DiceGame(BOARDS[30], shields=2)
    with pytest.raises(ValueError):
        ChangingBoardsGame([BOARDS[30], BOARDS[50]])


def test_greedy_is_the_first_best_action():
    assert greedy_policy([[0, 0, 0], [1, 3, 3]]).tolist() == [0, 1]


def test_random_starts_cover_the_board():
    game = SoloGame(BOARDS[30], random_start=True)
    game.seed(0)
    assert {game.reset() for _ in range(2000)} == set(range(29))


def test_changing_boards():
    boards = [random_board(50, 5, 5, random.Random(i)) for i in range(5)]
    game = ChangingBoardsGame(boards)
    game.seed(0)
    seen = set()
    for _ in range(100):
        game.reset()
        seen.add(boards.index(game.board))
        square = game.square
        state = game.step(3)[0]
        assert state + 1 == transition(game.board, square, 4)[0]
    assert seen == set(range(5))
    assert train(game, episodes=50).q.shape == (50, 6)


def test_changing_boards_moves_on_the_board_it_drew():
    boards = [random_board(50, 5, 5, random.Random(i)) for i in range(5)]
    game = ChangingBoardsGame(boards)
    game.seed(0)
    drawn = []
    for _ in range(30):
        game.reset()
        drawn.append(boards.index(game.board))
        for square in range(1, 50):
            for action in range(6):
                game.square, game.moves = square, 0
                state, reward, done, _ = game.step(action)
                new, want, over, _ = transition(game.board, square, action + 1)
                assert (state + 1, reward, done) == (new, want, over), (drawn, square, action)
    assert len(set(drawn)) == 5 and len(drawn) > len(set(drawn))  # first draws and repeats


def test_shaping_bonus_reaches_the_learner():
    plain = train(SoloGame(TRAP), moves=200)
    shaped = train(SoloGame(TRAP, bonus=lambda *_: 1000), moves=200)
    assert shaped.q.max() > 500 > plain.q.max()


def test_learning_random_dice():
    board = BOARDS[30]
    run = train(DiceGame(board, ("move", "pass")), episodes=4000, alpha=0.05)
    best = exact.solve_dice(board, ("move", "pass")).values[1, 0]
    got = exact.solve_dice(board, ("move", "pass"), policy=run.policy).values[1, 0]
    assert best - 5 < got <= best + 1e-8
    assert got > exact.solve_dice(board).values[1, 0] + 5


def test_td0_approaches_the_exact_values():
    board = BOARDS[30]
    values = td0(board, 3000)
    assert abs(values[0] - exact.solve_dice(board).values[1, 0]) < 3
    assert values[-1] == 0
