"""The answer key: exact solvers that are given the whole board. Learning agents never call them.

Two different questions are answered here and should not be mixed up:

* values (``value_iteration``, ``policy_value``, ``stochastic_value``, ``noisy_optimum``,
  ``solve_dice``) are discounted returns with *no* move limit, the target the learners aim for;
* wins (``win_chance``, ``dice_win_chance``) and ``clock_optimum`` respect the move limit n // 2.

Q arrays have shape (n, 6) with a row of zeros for the goal. Where a ``policy`` may be random it is
either one action per square or a table of probabilities with a row per square.
"""

import random
from collections import deque
from typing import NamedTuple

import numpy as np

from .board import (
    BRIEF,
    DICE,
    GAMMA,
    Board,
    Game,
    Rewards,
    dice_outcome,
    play,
    random_board,
    tables,
)

TOL = 1e-10


def _arrays(board, rewards):
    """(next square index, reward, done), each of shape (n - 1, 6)."""
    t = tables(board, rewards)
    return np.array(t.next) - 1, np.array(t.reward, float), np.array(t.done)


def _probs(board, policy) -> np.ndarray:
    """Any policy as probabilities of shape (n - 1, 6)."""
    policy = np.asarray(policy)
    if policy.ndim == 2:
        return policy[: board.n - 1].astype(float)
    return np.eye(6)[policy[: board.n - 1].astype(int)]


def noisy_probs(policy, eps: float) -> np.ndarray:
    """A policy that is replaced by a random die with probability ``eps``."""
    return eps / 6 + (1 - eps) * np.eye(6)[np.asarray(policy, int)]


def noisy_optimum(board, eps, rewards=BRIEF, gamma=GAMMA, tol=TOL) -> np.ndarray:
    """Q of the best play when a share ``eps`` of all dice is random; take argmax(1) as policy.

    Q[s, a] is the value of rolling a now and playing best (still with the noise) afterwards, so
    the value of the noisy game from s is (1 - eps) * max + eps * mean over Q[s].
    """
    if not 0 <= gamma < 1:
        raise ValueError("gamma must be below 1: a loop that pays would be worth infinity")
    nxt, reward, done = _arrays(board, rewards)
    value = np.zeros(board.n)
    while True:
        q = reward + gamma * ~done * value[nxt]
        new = (1 - eps) * q.max(1) + eps * q.mean(1)
        if np.abs(new - value[:-1]).max() < tol:
            return np.vstack([q, np.zeros(6)])
        value[:-1] = new


def value_iteration(board, rewards=BRIEF, gamma=GAMMA, tol=TOL) -> np.ndarray:
    """Optimal Q; ``argmax(1)`` is the perfect player (first best die on ties)."""
    return noisy_optimum(board, 0.0, rewards, gamma, tol)


class PolicyValue(NamedTuple):
    """``moves`` is None if the policy circles for ever; it may exceed the move limit."""

    value: float
    moves: int | None


def policy_value(board, policy, rewards=BRIEF, gamma=GAMMA, start=1) -> PolicyValue:
    """Exact value of a deterministic policy without a move limit."""
    t = tables(board, rewards)
    square, seen, got = start, {}, []
    while square not in seen:
        seen[square] = len(got)
        action = int(policy[square - 1])
        got.append(t.reward[square - 1][action])
        if t.done[square - 1][action]:
            return PolicyValue(_discounted(got, gamma), len(got))
        square = t.next[square - 1][action]
    head, loop = got[: seen[square]], got[seen[square] :]
    forever = _discounted(loop, gamma) / (1 - gamma ** len(loop))
    return PolicyValue(_discounted(head, gamma) + gamma ** len(head) * forever, None)


def _discounted(rewards, gamma):
    return sum(gamma**i * r for i, r in enumerate(rewards))


def gap(board, policy, rewards=BRIEF, gamma=GAMMA, best=None) -> float:
    """V*(1) - V_policy(1). Zero up to about 1e-8 for a perfect policy.

    Pass ``best = value_iteration(board, rewards, gamma)[0].max()`` when grading many policies.
    """
    if best is None:
        best = value_iteration(board, rewards, gamma)[0].max()
    return float(best - policy_value(board, policy, rewards, gamma).value)


def shortest_moves(board) -> dict:
    """Fewest moves from each square to the goal (squares that cannot reach it are missing)."""
    nxt = tables(board).next
    parents = {s: set() for s in range(1, board.n + 1)}
    for square, row in enumerate(nxt, start=1):
        for new in row:
            parents[new].add(square)
    dist, frontier = {board.n: 0}, deque([board.n])
    while frontier:
        square = frontier.popleft()
        for parent in parents[square]:
            if parent not in dist:
                dist[parent] = dist[square] + 1
                frontier.append(parent)
    return dist


def fewest_moves_policy(board) -> np.ndarray:
    """On each square the first die on a shortest route to the goal."""
    dist = shortest_moves(board)
    far = board.n * 6
    best = [min(range(6), key=lambda a: dist.get(row[a], far)) for row in tables(board).next]
    return np.array(best + [0])


def stochastic_value(board, policy, rewards=BRIEF, gamma=GAMMA, start=1) -> float:
    """Exact value of a random or deterministic policy without a move limit."""
    nxt, reward, done = _arrays(board, rewards)
    p = _probs(board, policy)
    move = np.zeros((board.n - 1, board.n))
    np.add.at(move, (np.arange(board.n - 1)[:, None], nxt), p * ~done)
    system = np.eye(board.n - 1) - gamma * move[:, :-1]
    return float(np.linalg.solve(system, (p * reward).sum(1))[start - 1])


class WinChance(NamedTuple):
    """``moves`` is the mean length of a game; a lost game counts as the full limit."""

    chance: float
    moves: float


def win_chance(board, policy, start=1, max_moves=None) -> WinChance:
    """Exact chance of reaching the goal within the move limit."""
    nxt, _, done = _arrays(board, BRIEF)
    p = _probs(board, policy)
    here = np.zeros(board.n)
    here[start - 1] = 1
    won = moves = 0.0
    for _ in range(board.max_moves if max_moves is None else max_moves):
        moves += here.sum()
        flow = here[:-1, None] * p
        won += flow[done].sum()
        here = np.bincount(nxt[~done], flow[~done], minlength=board.n)
    return WinChance(float(won), float(moves))


def expected_length(board) -> float:
    """Mean number of random rolls from square 1 to the goal, with no decisions and no limit."""
    nxt, _, done = _arrays(board, BRIEF)
    move = np.zeros((board.n - 1, board.n))
    np.add.at(move, (np.arange(board.n - 1)[:, None], nxt), ~done / 6)
    return float(np.linalg.solve(np.eye(board.n - 1) - move[:, :-1], np.ones(board.n - 1))[0])


class ClockOptimum(NamedTuple):
    value: float
    policy: np.ndarray  # policy[moves already played][square - 1]
    game: Game


def clock_optimum(board, rewards=BRIEF, gamma=GAMMA, max_moves=None) -> ClockOptimum:
    """Best play for someone who also sees how many moves are left (backward induction)."""
    limit = board.max_moves if max_moves is None else max_moves
    nxt, reward, done = _arrays(board, rewards)
    value = np.zeros(board.n)
    policy = np.zeros((limit, board.n), int)
    for move in reversed(range(limit)):
        q = reward + gamma * ~done * value[nxt]
        policy[move, :-1] = q.argmax(1)
        value[:-1] = q.max(1)
    game = play(board, policy, rewards=rewards, gamma=gamma, max_moves=limit)
    return ClockOptimum(float(value[0]), policy, game)


def safe_board(
    n, snakes, ladders, rng: random.Random, rewards: Rewards = BRIEF, gamma=GAMMA
) -> Board:
    """A random board whose reward-optimal policy finishes in time (the notebook's filter).

    It silently drops the boards on which the reward pays for circling, so any result that uses
    it has to say so.
    """
    while True:
        board = random_board(n, snakes, ladders, rng)
        best = value_iteration(board, rewards, gamma).argmax(1)
        if play(board, best, rewards=rewards, gamma=gamma).success:
            return board


def _dice_arrays(board, actions, rewards):
    """(next square, shields, reward, done), each of shape (n - 1, 6, 2, len(actions))."""
    out = [
        dice_outcome(board, square, roll, shields, action, rewards)
        for square in range(1, board.n)
        for roll in DICE
        for shields in (0, 1)
        for action in actions
    ]
    shape = (board.n - 1, 6, 2, len(actions))
    return tuple(np.array(column).reshape(shape) for column in zip(*out))


def _chosen(board, policy, shape):
    """The policy's action in every non-final dice state, ready for take_along_axis."""
    return np.asarray(policy, int).reshape(board.n, 6, 2)[:-1, ..., None].reshape(*shape[:3], 1)


class DiceSolution(NamedTuple):
    policy: np.ndarray  # action index per dice_state(square, roll, shields), length 12 n
    values: np.ndarray  # values[square, shields] before the roll, shape (n + 1, 2)


def solve_dice(
    board, actions=("move",), rewards=BRIEF, gamma=GAMMA, policy=None, tol=TOL
) -> DiceSolution:
    """Random dice: the environment rolls, then the player picks one of ``actions``.

    With ``policy`` that policy is evaluated instead of optimised. The value of a whole game is
    ``values[1, shields at the start]``.
    """
    nxt, shields, reward, done = _dice_arrays(board, actions, rewards)
    pick = None if policy is None else _chosen(board, policy, reward.shape)
    values = np.zeros((board.n + 1, 2))
    while True:
        q = reward + gamma * ~done * values[nxt, shields]
        played = q.max(-1) if pick is None else np.take_along_axis(q, pick, -1)[..., 0]
        new = played.mean(1)
        change = np.abs(new - values[1 : board.n]).max()
        values[1 : board.n] = new
        if change < tol:
            break
    if policy is None:
        q = reward + gamma * ~done * values[nxt, shields]
        policy = np.zeros(board.n * 12, int)
        policy[: (board.n - 1) * 12] = q.argmax(-1).ravel()
    return DiceSolution(np.asarray(policy, int), values)


def dice_win_chance(board, policy, actions=("move",), shields=0, max_moves=None) -> WinChance:
    """``win_chance`` for a random-dice policy (one action per dice_state)."""
    nxt, left, reward, done = _dice_arrays(board, actions, BRIEF)
    pick = _chosen(board, policy, reward.shape)
    nxt, left, done = (np.take_along_axis(a, pick, -1)[..., 0] for a in (nxt, left, done))
    target = (nxt - 1) * 2 + left
    here = np.zeros((board.n, 2))
    here[0, shields] = 1
    won = moves = 0.0
    for _ in range(board.max_moves if max_moves is None else max_moves):
        moves += here.sum()
        flow = np.repeat(here[:-1, None, :], 6, axis=1) / 6
        won += flow[done].sum()
        here = np.bincount(target[~done], flow[~done], minlength=board.n * 2).reshape(board.n, 2)
    return WinChance(float(won), float(moves))
