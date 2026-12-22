"""Q-learning, SARSA and TD(0) on tables, and the games they are played on.

A game has ``n_states``, ``n_actions``, ``max_moves``, ``sign``, ``rng``, ``seed(seed)``,
``reset() -> state`` and ``step(action) -> (state, reward, terminated, truncated)``. The Gymnasium
environments wrap the same objects. A game's randomness (``rng``) is separate from the learner's,
as it was in the notebook, so results match the notebook exactly.
"""

import random
from dataclasses import dataclass

import numpy as np

from .board import BRIEF, GAMMA, dice_outcome, dice_state, tables


class SoloGame:
    """The core game: choose the die. The state is ``square - 1``."""

    n_actions = 6
    sign = 1  # the next state's value counts for me

    def __init__(self, board, rewards=BRIEF, *, bonus=None, random_start=False):
        self.random_start, self.rng = random_start, None
        self._rewards, self._bonus = rewards, bonus
        self._use(board)
        self.square, self.moves = 1, 0

    def _use(self, board):
        self.board, self.n_states, self.max_moves = board, board.n, board.max_moves
        self._tables = tables(board, self._rewards, self._bonus)

    def seed(self, seed):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.square = int(self.rng.integers(1, self.board.n)) if self.random_start else 1
        self.moves = 0
        return self.square - 1

    def step(self, action):
        row = self.square - 1
        self.square = self._tables.next[row][action]
        self.moves += 1
        done = self._tables.done[row][action]
        truncated = not done and self.moves >= self.max_moves
        return self.square - 1, self._tables.reward[row][action], done, truncated


class ChangingBoardsGame(SoloGame):
    """A board drawn from ``boards`` (all of one size) at every reset. The state is still the
    square, so a table cannot know which board it is on."""

    def __init__(self, boards, rewards=BRIEF):
        if len({b.n for b in boards}) != 1:
            raise ValueError("all boards must have the same size")
        super().__init__(boards[0], rewards)
        self.boards = boards
        self._cache = {}

    def _use(self, board):
        self.board, self.n_states, self.max_moves = board, board.n, board.max_moves
        self._tables = None

    def reset(self):
        i = int(self.rng.integers(len(self.boards)))
        if i not in self._cache:
            self._cache[i] = tables(self.boards[i], self._rewards)
        self.board, self._tables = self.boards[i], self._cache[i]
        return super().reset()


class DiceGame:
    """Random dice: see the roll, then pick one of ``actions`` ('move', 'pass', 'shield').
    The state is ``dice_state(square, roll, shields)``."""

    sign = 1

    def __init__(self, board, actions=("move",), shields=0, rewards=BRIEF):
        if shields not in (0, 1):
            raise ValueError("shields must be 0 or 1")
        self.board, self.actions, self.start_shields = board, actions, shields
        self.n_states, self.n_actions = board.n * 12, len(actions)
        self.max_moves, self.rng = board.max_moves, None
        self._outcome = {
            (square, roll, left, a): dice_outcome(board, square, roll, left, name, rewards)
            for square in range(1, board.n)
            for roll in range(1, 7)
            for left in (0, 1)
            for a, name in enumerate(actions)
        }
        self.square, self.shields, self.roll, self.moves = 1, shields, 1, 0

    def seed(self, seed):
        self.rng = random.Random(seed)

    def reset(self):
        self.square, self.shields, self.moves = 1, self.start_shields, 0
        self.roll = self.rng.randint(1, 6)
        return dice_state(self.square, self.roll, self.shields)

    def step(self, action):
        key = (self.square, self.roll, self.shields, action)
        self.square, self.shields, reward, done = self._outcome[key]
        self.moves += 1
        self.roll = self.rng.randint(1, 6)
        truncated = not done and self.moves >= self.max_moves
        return dice_state(self.square, self.roll, self.shields), reward, done, truncated


def epsilon_greedy(q_row, epsilon, rng):
    """Random action with probability epsilon, otherwise the best one (ties broken at random).

    The calls on ``rng`` are the notebook's: changing them changes every reproduced number.
    """
    if rng.random() < epsilon:
        return rng.randrange(len(q_row))
    best = max(q_row)
    return rng.choice([a for a, q in enumerate(q_row) if q == best])


def greedy_policy(q) -> np.ndarray:
    """First best action of every state (unvisited states therefore get action 0, die 1)."""
    return np.asarray(q).argmax(1)


@dataclass
class Run:
    """What a training run leaves behind."""

    q: np.ndarray  # (states, actions)
    policy: np.ndarray  # greedy_policy(q)
    log: np.ndarray  # one row per finished episode: total reward, moves, reached the end (0/1)
    moves: int  # moves played in training
    checkpoints: list  # (moves played, greedy policy) at the requested move counts
    evals: list  # (episode, moves played, eval_fn(policy)) every eval_every episodes and at the end
    snapshots: dict  # episode -> Q before that episode


def train(
    game,
    algo="q",
    *,
    episodes=None,
    moves=None,
    alpha=0.2,
    gamma=GAMMA,
    eps_start=1.0,
    eps_end=0.05,
    decay_frac=0.6,
    seed=0,
    q=None,
    checkpoints=(),
    eval_fn=None,
    eval_every=10,
    snapshots=(),
) -> Run:
    """Q-learning (``algo='q'``) or SARSA (``'sarsa'``) with epsilon-greedy exploration.

    The budget is either ``episodes`` or ``moves`` (the last game is then cut off). Epsilon falls
    linearly over the first ``decay_frac`` of the budget and changes between games only. ``q`` is
    a starting table. Watching a run (checkpoints, evals, snapshots) never changes it.
    """
    if (episodes is None) == (moves is None):
        raise ValueError("give exactly one of episodes and moves")
    if algo not in ("q", "sarsa"):
        raise ValueError(f"unknown algorithm {algo!r}")
    rng = random.Random(seed)
    game.seed(seed)
    table = (
        [[0.0] * game.n_actions for _ in range(game.n_states)]
        if q is None
        else [[float(v) for v in row] for row in q]
    )
    q_learning, discount = algo == "q", gamma * game.sign
    budget = float("inf") if moves is None else moves
    decay = max(1, decay_frac * (episodes if moves is None else moves))
    due = sorted(set(checkpoints), reverse=True)
    out = Run(None, None, None, 0, [], [], {})
    log, played, episode = [], 0, 0

    def greedy():
        return np.array([row.index(max(row)) for row in table])

    while due and due[-1] <= 0:
        out.checkpoints.append((due.pop(), greedy()))

    while played < budget and (episodes is None or episode < episodes):
        if episode in snapshots:
            out.snapshots[episode] = np.array(table)
        if eval_fn and episode % eval_every == 0:
            out.evals.append((episode, played, eval_fn(greedy())))
        progress = episode if moves is None else played
        eps = max(eps_end, eps_start - (eps_start - eps_end) * progress / decay)
        state = game.reset()
        action = epsilon_greedy(table[state], eps, rng)
        total, length, over, terminated = 0.0, 0, False, False
        while not over and played < budget:
            new, reward, terminated, truncated = game.step(action)
            next_action = epsilon_greedy(table[new], eps, rng)
            if terminated:
                target = reward
            elif q_learning:
                target = reward + discount * max(table[new])
            else:
                target = reward + discount * table[new][next_action]
            table[state][action] += alpha * (target - table[state][action])
            state, action = new, next_action
            total += reward
            length += 1
            played += 1
            over = terminated or truncated
            if due and played >= due[-1]:
                out.checkpoints.append((due.pop(), greedy()))
        if over:
            log.append((total, length, float(terminated)))
        episode += 1

    if eval_fn:
        out.evals.append((episode, played, eval_fn(greedy())))
    out.q = np.array(table)
    out.policy = greedy_policy(out.q)
    out.log = np.array(log, float).reshape(-1, 3)
    out.moves = played
    return out


def td0(board, episodes, alpha=0.02, gamma=GAMMA, seed=0, rewards=BRIEF) -> np.ndarray:
    """TD(0) prediction of each square's value under random dice, ``values[square - 1]``."""
    game = DiceGame(board, rewards=rewards)
    game.seed(seed)
    values = [0.0] * board.n
    for _ in range(episodes):
        game.reset()
        over = False
        while not over:
            here = game.square - 1
            _, reward, terminated, truncated = game.step(0)
            ahead = 0 if terminated else gamma * values[game.square - 1]
            values[here] += alpha * (reward + ahead - values[here])
            over = terminated or truncated
    return np.array(values)
