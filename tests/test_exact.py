"""Every solver against an independent method."""

import itertools
import random

import numpy as np
import pytest

from smartdice import exact
from smartdice.board import (
    BOARDS,
    BRIEF,
    STEP_COST,
    TRAP,
    Board,
    Rewards,
    play,
    random_board,
    transition,
)
from smartdice.tabular import DiceGame

FARM = Rewards(ladder=50, snake=-1)
TINY = Board("tiny", 7, {3: 5}, {6: 2})


def all_policies(board):
    for actions in itertools.product(range(6), repeat=board.n - 1):
        yield (*actions, 0)


def simulate(board, probs, games, seed, limit, gamma=0.95):
    """(won, moves, discounted return) per game, from transition() alone."""
    rng = random.Random(seed)
    cumulative = np.cumsum(probs, axis=1).tolist()
    out = []
    for _ in range(games):
        square, moves, done, disc = 1, 0, False, 0.0
        while not done and moves < limit:
            die = rng.choices(range(1, 7), cum_weights=cumulative[square - 1])[0]
            square, r, done, _ = transition(board, square, die)
            disc += gamma**moves * r
            moves += 1
        out.append((done, moves, disc))
    return np.array(out, float)


def assert_within_4_se(sample, expected):
    assert abs(sample.mean() - expected) <= 4 * sample.std() / np.sqrt(len(sample))


def mixed_probs(board, seed=0):
    return np.random.default_rng(seed).dirichlet(np.ones(6), board.n)


def test_shortest_moves_against_brute_force():
    board = BOARDS[50]
    dist = exact.shortest_moves(board)
    for start in range(1, board.n):
        frontier, moves = {start}, 0
        while board.n not in frontier:
            frontier = {transition(board, s, d)[0] for s in frontier for d in range(1, 7)}
            moves += 1
        assert dist[start] == moves


def test_fewest_moves_policy_takes_that_many_moves():
    for board in (*BOARDS.values(), TRAP):
        policy = exact.fewest_moves_policy(board)
        assert play(board, policy).moves == exact.shortest_moves(board)[1]


@pytest.mark.parametrize("rewards", [BRIEF, FARM], ids=["brief", "farming"])
def test_value_iteration_against_every_policy(rewards):
    q = exact.value_iteration(TINY, rewards)
    values = {p: exact.policy_value(TINY, p, rewards).value for p in all_policies(TINY)}
    assert q[0].max() == pytest.approx(max(values.values()), abs=1e-8)
    best = q.argmax(1)
    assert values[tuple(best)] == pytest.approx(q[0].max(), abs=1e-8)
    loops = exact.policy_value(TINY, best, rewards).moves is None
    assert loops == (rewards == FARM)


def test_ties_take_the_first_die():
    flat = Board("flat", 7, {}, {})
    # from square 1, rolls of 6 reach the goal; on square 6 only a 1 does
    q = exact.value_iteration(flat)
    assert q.argmax(1).tolist() == [5, 4, 3, 2, 1, 0, 0]
    # on square 6 the five overshooting dice are exactly equal
    assert q[5].argmax() == 0 and len(set(q[5][1:])) == 1


def test_loop_value_against_a_long_roll_out():
    rng = random.Random(1)
    looping = 0
    for _ in range(30):
        policy = [rng.randrange(6) for _ in range(30)]
        value, moves = exact.policy_value(TRAP, policy)
        roll_out = play(TRAP, policy, max_moves=2000)
        assert value == pytest.approx(roll_out.disc, abs=1e-9)
        assert (moves is None) == (not roll_out.success)
        looping += moves is None
    assert looping > 0
    circle = exact.value_iteration(TRAP).argmax(1)
    value, moves = exact.policy_value(TRAP, circle)
    assert moves is None
    assert value == pytest.approx(play(TRAP, circle, max_moves=2000).disc, abs=1e-9)


def test_policy_value_from_another_square_and_past_the_limit():
    value, moves = exact.policy_value(BOARDS[30], [0] * 30, start=28)
    assert (value, moves) == (pytest.approx(-1 + 0.95 * 100), 2)
    slow = Board("slow", 30, {}, {})
    value, moves = exact.policy_value(slow, [0] * 30)
    assert moves == 29 > slow.max_moves and not play(slow, [0] * 30).success


def test_gap():
    board = BOARDS[100]
    best = exact.value_iteration(board).argmax(1)
    assert abs(exact.gap(board, best)) < 1e-8
    assert exact.gap(board, exact.fewest_moves_policy(board)) > 1
    assert exact.gap(board, best, best=1000) > 800


def test_gamma_is_used():
    board = BOARDS[50]
    assert exact.value_iteration(board, gamma=0.0)[0, 0] == -1
    short = exact.policy_value(board, [5] * 50, gamma=0.5).value
    assert short == pytest.approx(play(board, [5] * 50, gamma=0.5, max_moves=500).disc)
    with pytest.raises(ValueError):
        exact.value_iteration(board, gamma=1.0)


def test_step_cost_never_loops_and_takes_the_fewest_moves():
    for seed in range(100):
        board = random_board(100, 8, 8, random.Random(seed))
        policy = exact.value_iteration(board, STEP_COST).argmax(1)
        assert exact.policy_value(board, policy, STEP_COST).moves == exact.shortest_moves(board)[1]


def test_stochastic_value_of_a_deterministic_policy():
    board = BOARDS[50]
    policy = exact.value_iteration(board).argmax(1)
    value = exact.policy_value(board, policy).value
    assert exact.stochastic_value(board, policy) == pytest.approx(value)


def test_stochastic_value_against_simulation():
    board = BOARDS[30]
    probs = mixed_probs(board)
    sample = simulate(board, probs, 20_000, seed=2, limit=250)
    assert_within_4_se(sample[:, 2], exact.stochastic_value(board, probs))


@pytest.mark.parametrize("n", [30, 50])
def test_win_chance_against_simulation(n):
    board = BOARDS[n]
    probs = mixed_probs(board, n)
    sample = simulate(board, probs, 20_000, seed=n, limit=board.max_moves)
    chance, moves = exact.win_chance(board, probs)
    assert 0.1 < chance < 0.99
    assert_within_4_se(sample[:, 0], chance)
    assert_within_4_se(sample[:, 1], moves)


def test_win_chance_move_limit_is_exact():
    board = BOARDS[30]
    best = exact.value_iteration(board).argmax(1)
    assert exact.win_chance(board, best, max_moves=2).chance == 0
    assert exact.win_chance(board, best, max_moves=3) == (1, 3)
    assert exact.win_chance(board, best, start=24, max_moves=1) == (1, 1)


def test_expected_length_is_the_limit_of_win_chance():
    board = BOARDS[50]
    uniform = np.full((50, 6), 1 / 6)
    long_game = exact.win_chance(board, uniform, max_moves=3000)
    assert long_game.moves == pytest.approx(exact.expected_length(board))


@pytest.mark.parametrize("eps", [0.4, 1.0])
def test_noisy_optimum_against_every_policy(eps):
    q = exact.noisy_optimum(TINY, eps, FARM)
    claimed = (1 - eps) * q[0].max() + eps * q[0].mean()
    noisy = exact.noisy_probs(q.argmax(1), eps)
    assert exact.stochastic_value(TINY, noisy, FARM) == pytest.approx(claimed, abs=1e-8)
    rng = random.Random(0)
    for policy in rng.sample(list(all_policies(TINY)), 3000):
        other = exact.stochastic_value(TINY, exact.noisy_probs(policy, eps), FARM)
        assert other <= claimed + 1e-8


def test_noisy_optimum_beats_the_clean_optimum_under_noise():
    board = BOARDS[100]
    values = [
        exact.stochastic_value(board, exact.noisy_probs(q.argmax(1), 0.4))
        for q in (exact.noisy_optimum(board, 0.4), exact.value_iteration(board))
    ]
    assert values[0] > values[1] + 0.5


@pytest.mark.parametrize("rewards", [BRIEF, FARM], ids=["brief", "farming"])
def test_clock_optimum_against_brute_force(rewards):
    board = Board("tiny", 14, {3: 9}, {11: 2})
    limit = 4
    best = -np.inf
    for dice in itertools.product(range(1, 7), repeat=limit):
        square, disc = 1, 0.0
        for move, die in enumerate(dice):
            square, r, done, _ = transition(board, square, die, rewards)
            disc += 0.95**move * r
            if done:
                break
        best = max(best, disc)
    found = exact.clock_optimum(board, rewards, max_moves=limit)
    assert found.value == pytest.approx(best)
    assert found.game.disc == pytest.approx(best)


def test_clock_optimum_stops_circling_in_time():
    forever = exact.value_iteration(TRAP).argmax(1)
    assert not play(TRAP, forever).success
    clock = exact.clock_optimum(TRAP)
    assert clock.game.success and clock.game.moves > exact.shortest_moves(TRAP)[1]
    assert clock.value >= play(TRAP, forever).disc


def test_safe_board_drops_looping_boards():
    rng = random.Random(0)
    for _ in range(40):
        board = exact.safe_board(100, 8, 8, rng)
        assert play(board, exact.value_iteration(board).argmax(1)).success


def test_safe_board_skips_a_board_that_circles():
    def finishes(board):
        return play(board, exact.value_iteration(board).argmax(1)).success

    rng = random.Random(24)  # with this seed perfect play circles on the first board
    first, second = (random_board(100, 8, 8, rng) for _ in range(2))
    assert not finishes(first) and finishes(second)
    assert exact.safe_board(100, 8, 8, random.Random(24)) == second


def test_random_dice_without_a_choice_is_the_random_player():
    board = BOARDS[50]
    uniform = np.full((50, 6), 1 / 6)
    solution = exact.solve_dice(board)
    assert solution.values[1, 0] == pytest.approx(exact.stochastic_value(board, uniform))
    chance = exact.dice_win_chance(board, solution.policy)
    assert chance == pytest.approx(exact.win_chance(board, uniform))


@pytest.mark.parametrize("actions, shields", [(("move", "pass"), 0), (("move", "shield"), 1)])
def test_dice_optimum(actions, shields):
    board = BOARDS[30]
    best = exact.solve_dice(board, actions)
    again = exact.solve_dice(board, actions, policy=best.policy)
    assert again.values == pytest.approx(best.values, abs=1e-8)
    rng = np.random.default_rng(0)
    for _ in range(20):
        other = exact.solve_dice(board, actions, policy=rng.integers(len(actions), size=360))
        assert np.all(other.values <= best.values + 1e-8)

    game = DiceGame(board, actions, shields)
    game.seed(5)
    sample = []
    for _ in range(20_000):
        state, over, disc, move = game.reset(), False, 0.0, 0
        while not over:
            state, r, terminated, truncated = game.step(best.policy[state])
            disc += 0.95**move * r
            move += 1
            over = terminated or truncated
        sample.append((terminated, move))
    sample = np.array(sample, float)
    chance = exact.dice_win_chance(board, best.policy, actions, shields)
    assert_within_4_se(sample[:, 0], chance.chance)
    assert_within_4_se(sample[:, 1], chance.moves)
