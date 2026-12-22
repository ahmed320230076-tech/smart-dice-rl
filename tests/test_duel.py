import random
from functools import cache

import numpy as np
import pytest

from smartdice.board import BOARDS, Board, random_board, transition
from smartdice.duel import (
    DRAW,
    LOSS,
    WIN,
    AgainstGame,
    Duel,
    SelfPlayGame,
    self_play,
    train_against,
)

SMALL = Board("small", 16, {3: 9, 6: 12}, {11: 2, 14: 5})


def test_capture_and_safe_squares():
    duel = Duel(BOARDS[30])
    assert duel.move(1, 5, 4) == (5, 1)  # captured
    assert duel.move(1, 12, 2) == (12, 12)  # 12 is a ladder top
    assert duel.move(10, 5, 4) == (5, 1)  # caught at the tail of a snake
    assert duel.move(27, 1, 3) == (30, 1)


def minimax(board):
    """(label, plies) of a position by depth-limited search, written apart from Duel."""
    safe = {1, *board.ladders.values()}

    def children(me, other):
        for die in range(1, 7):
            mine, _, done, _ = transition(board, me, die)
            theirs = 1 if mine == other and other not in safe else other
            yield None if done else (theirs, mine)

    @cache
    def can_win(me, other, plies):
        return plies >= 1 and any(
            c is None or must_lose(*c, plies - 1) for c in children(me, other)
        )

    @cache
    def must_lose(me, other, plies):
        return plies >= 2 and all(
            c is not None and can_win(*c, plies - 1) for c in children(me, other)
        )

    def solve(me, other, depth):
        for plies in range(1, depth + 1):
            if can_win(me, other, plies):
                return WIN, plies
            if must_lose(me, other, plies):
                return LOSS, plies
        return DRAW, 0

    return solve


@pytest.mark.parametrize(
    "board",
    [SMALL, *(random_board(14, 2, 2, random.Random(s)) for s in range(3))],
    ids=["small", "r0", "r1", "r2"],
)
def test_labels_against_minimax(board):
    duel = Duel(board)
    solution = duel.solve()
    search = minimax(board)
    depth = int(solution.plies.max()) + 15
    for me, other in duel.positions:
        i = duel.index(me, other)
        assert (solution.label[i], solution.plies[i]) == search(me, other, depth), (me, other)


def test_the_three_labels_occur():
    counts = Duel(BOARDS[50]).counts()
    assert min(counts.values()) > 0 and sum(counts.values()) == 49 * 49


@pytest.fixture(scope="module")
def duel50():
    return Duel(BOARDS[50])


def players(duel):
    return [
        duel.random_player(),
        duel.rule_player(0.0),
        duel.rule_player(0.2),
        duel.solo_player(),
        duel.perfect_player(),
    ]


def test_players_are_probability_tables(duel50):
    for table in players(duel50):
        assert table.shape == (2500, 6) and np.allclose(table.sum(1), 1) and table.min() >= 0


def test_rule_player(duel50):
    rule = duel50.rule_player()
    assert rule[duel50.index(45, 7)].argmax() == 4  # wins with a 5
    assert rule[duel50.index(1, 6)].argmax() == 4  # captures on 6 rather than climbing to 15
    assert rule[duel50.index(1, 1)].argmax() == 1  # else highest: 3 -> 15
    noisy = duel50.rule_player(0.6)
    assert noisy[duel50.index(1, 1)].tolist() == pytest.approx([0.1, 0.5, 0.1, 0.1, 0.1, 0.1])


def test_perfect_player_shares_equal_moves(duel50):
    table = duel50.perfect_player()
    label, plies = duel50.solve()
    succ = duel50.successors
    shared = 0
    for me, other in duel50.positions:
        i = duel50.index(me, other)
        ranks = []  # (result for me, then sooner wins and later losses)
        for child in succ[i]:
            if child == duel50.size:
                ranks.append((WIN, 0))
            else:
                mine = -label[child]
                ranks.append((mine, -mine * plies[child]))
        best = np.array([r == max(ranks) for r in ranks])
        assert np.allclose(table[i], best / best.sum()), (me, other)
        shared += best.sum() > 1
    assert shared > 0


def test_perfect_player_never_loses_a_drawn_game(duel50):
    assert duel50.solve().label[duel50.index(1, 1)] == DRAW
    perfect = duel50.perfect_player()
    for other in players(duel50):
        assert duel50.match(perfect, other).second == 0
        assert duel50.match(other, perfect).first == 0


def play_out(board, first, second, games, seed):
    """Share of games won by the first and by the second seat, from transition() alone."""
    safe = {1, *board.ladders.values()}
    rng = random.Random(seed)
    cumulative = [np.cumsum(t, axis=1).tolist() for t in (first, second)]
    won = [0, 0]
    for _ in range(games):
        squares = [1, 1]
        for ply in range(2 * (board.n // 2)):
            seat = ply % 2
            me, other = squares[seat], squares[1 - seat]
            row = cumulative[seat][(me - 1) * board.n + other - 1]
            me, _, done, _ = transition(board, me, rng.choices(range(1, 7), cum_weights=row)[0])
            if done:
                won[seat] += 1
                break
            squares[seat] = me
            if me == other and other not in safe:
                squares[1 - seat] = 1
    return np.array(won) / games


def test_match_against_simulation():
    duel = Duel(SMALL)
    first, second = duel.random_player(), duel.rule_player(0.6)
    exact = duel.match(first, second)
    assert min(exact) > 0.001 and sum(exact) == pytest.approx(1)
    games = 40_000
    for share, p in zip(play_out(SMALL, first, second, games, 1), exact):
        assert abs(share - p) <= 4 * np.sqrt(p * (1 - p) / games)


def test_match_move_limit():
    duel = Duel(BOARDS[30])
    perfect = duel.perfect_player()
    assert duel.match(perfect, perfect, max_moves=2).nobody == 1
    assert duel.match(perfect, perfect, max_moves=3).first == pytest.approx(1)


@pytest.mark.parametrize("starter", ["agent", "opponent"])
def test_training_game_is_the_match(duel50, starter):
    """AgainstGame, played with a fixed table, gives the chances match() computes."""
    player, opponent = duel50.solo_player(), duel50.rule_player(0.2)
    order = (player, opponent) if starter == "agent" else (opponent, player)
    result = duel50.match(*order)
    expected = result.first if starter == "agent" else result.second
    game = AgainstGame(duel50, starter=starter)
    game.seed(3)
    actions = player.argmax(1)
    games, wins = 6000, 0
    for _ in range(games):
        state, over = game.reset(), False
        while not over:
            state, reward, terminated, truncated = game.step(int(actions[state]))
            over = terminated or truncated
        wins += reward == 99
    assert abs(wins / games - expected) <= 4 * np.sqrt(expected * (1 - expected) / games)


def test_a_table_can_be_the_opponent(duel50):
    game = AgainstGame(duel50, duel50.random_player(), noise=0, starter="opponent")
    game.seed(0)
    reached = {game.reset() for _ in range(300)}
    assert len(reached) == 6


def test_train_against(duel50):
    run = train_against(duel50, episodes=3000, seed=1)
    learned = duel50.from_actions(run.policy)
    rule = duel50.rule_player(0.2)
    assert duel50.match(learned, rule).first > 0.9
    assert run.q.shape == (2500, 6) and set(np.unique(run.log[:, 0] > 0)) <= {False, True}


def test_a_self_play_game_nobody_wins_ends_at_the_cap(duel50):
    game = SelfPlayGame(duel50)
    assert game.max_moves == BOARDS[50].n  # n // 2 moves for each of the two players
    game.reset()
    moves, over = 0, False
    while not over and moves <= game.max_moves:
        die = next(d for d in range(1, 7) if duel50.move(game.me, game.other, d)[0] < 50)
        _, reward, terminated, over = game.step(die - 1)
        assert reward == 0 and not terminated
        moves += 1
    assert over and moves == 50


def test_self_play_learns_the_solved_values():
    duel = Duel(SMALL)
    run = self_play(duel, episodes=30_000)
    label, plies = duel.solve()
    learned = duel.from_actions(run.policy)
    # where every die was tried: +-gamma^(plies - 1) for a won or lost position
    tried = (run.q != 0).all(1) & (label != DRAW)
    assert (label[tried] == WIN).sum() > 20 and (label[tried] == LOSS).sum() > 10
    assert run.q[tried].max(1) == pytest.approx(label[tried] * 0.95 ** (plies[tried] - 1.0))
    perfect = duel.perfect_player()
    assert duel.match(learned, perfect) == pytest.approx(duel.match(perfect, perfect))
    assert run.q.max() <= 1 and run.q.min() >= -1
