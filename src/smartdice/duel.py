"""The two-player race: full solution, players, exact matches and the two ways of learning it.

Players alternate, each choosing a die. Landing on the opponent sends them back to square 1,
unless they stand on a ladder top or on 1. A position is always seen by the player to move,
``index(me, other) = (me - 1) * n + other - 1``. A player is a table of probabilities of shape
(n * n, 6) over those positions.
"""

import random
from functools import cached_property
from typing import NamedTuple

import numpy as np

from .board import tables
from .exact import fewest_moves_policy
from .tabular import Run, train

WIN, DRAW, LOSS = 1, 0, -1


class Solution(NamedTuple):
    """Per position, for the player to move. ``plies`` counts single moves to the end of the game
    under best play (winner fastest, loser slowest); it is 0 for draws and finished positions."""

    label: np.ndarray  # WIN, DRAW or LOSS
    plies: np.ndarray


class Match(NamedTuple):
    first: float
    second: float
    nobody: float


class Duel:
    def __init__(self, board):
        self.board, self.n = board, board.n
        self.size = board.n**2
        self.safe = {1, *board.ladders.values()}
        self._next = tables(board).next

    def index(self, me: int, other: int) -> int:
        return (me - 1) * self.n + other - 1

    def move(self, me: int, other: int, die: int):
        """(my square, their square) after my move; I have won if mine is n."""
        me = self._next[me - 1][die - 1]
        if me == other and other not in self.safe:
            other = 1
        return me, other

    @property
    def positions(self):
        """All (me, other) with the game still running."""
        return ((me, other) for me in range(1, self.n) for other in range(1, self.n))

    @cached_property
    def successors(self) -> np.ndarray:
        """Shape (size, 6): the position the opponent then faces, or ``size`` if the move wins.
        Rows of finished positions are never used."""
        out = np.full((self.size, 6), self.size)
        for me, other in self.positions:
            for die in range(1, 7):
                mine, theirs = self.move(me, other, die)
                if mine < self.n:
                    out[self.index(me, other), die - 1] = self.index(theirs, mine)
        return out

    @cached_property
    def _running(self) -> np.ndarray:
        running = np.zeros(self.size, bool)
        running[[self.index(*p) for p in self.positions]] = True
        return running

    def solve(self) -> Solution:
        """Retrograde analysis of the race without a move limit.

        Round k labels the positions decided in k plies: a win has a move to a lost position, a
        loss has only moves to won ones. What is never labelled is a draw.
        """
        return self._solution

    @cached_property
    def _solution(self):
        succ = self.successors
        label = np.zeros(self.size + 1, int)
        plies = np.zeros(self.size + 1, int)
        label[self.size] = LOSS  # a winning move leaves the opponent in a lost position
        ply = 0
        while True:
            ply += 1
            seen = label[succ]
            open_ = self._running & (label[:-1] == DRAW)
            wins = open_ & (seen == LOSS).any(1)
            losses = open_ & (seen == WIN).all(1)
            if not (wins.any() or losses.any()):
                return Solution(label[:-1], plies[:-1])
            label[:-1][wins], label[:-1][losses] = WIN, LOSS
            plies[:-1][wins | losses] = ply

    def counts(self) -> dict:
        """Number of running positions that are won, lost and drawn for the player to move."""
        label = self.solve().label[self._running]
        names = {"win": WIN, "loss": LOSS, "draw": DRAW}
        return {name: int((label == value).sum()) for name, value in names.items()}

    # Players

    def from_actions(self, actions) -> np.ndarray:
        """A deterministic player from one action per position (e.g. a learned policy)."""
        return np.eye(6)[np.asarray(actions, int)]

    def random_player(self) -> np.ndarray:
        return np.full((self.size, 6), 1 / 6)

    def rule_player(self, noise=0.0) -> np.ndarray:
        """Win, else capture, else move to the highest square; the first such die.
        A share ``noise`` of the moves is random."""
        actions = np.zeros(self.size, int)
        for me, other in self.positions:

            def worth(a, me=me, other=other):
                mine, theirs = self.move(me, other, a + 1)
                return mine == self.n, theirs != other, mine

            actions[self.index(me, other)] = max(range(6), key=worth)
        return noise / 6 + (1 - noise) * self.from_actions(actions)

    def solo_player(self) -> np.ndarray:
        """The fastest route to the goal, ignoring the opponent."""
        return self.from_actions(np.repeat(fewest_moves_policy(self.board), self.n))

    def perfect_player(self) -> np.ndarray:
        """Win as fast as possible, else keep the draw, else lose as slowly as possible.
        Equally good dice share the probability."""
        label, plies = self.solve()
        mine = -np.append(label, LOSS)[self.successors]
        # A win is better the sooner it comes and a loss the later; no game has size + 1 plies.
        rank = mine * (self.size + 1 - np.append(plies, 0)[self.successors])
        best = rank == rank.max(1, keepdims=True)
        return best / best.sum(1, keepdims=True)

    def match(self, first, second, max_moves=None) -> Match:
        """Exact outcome chances when each player has at most ``max_moves`` (n // 2) moves."""
        limit = self.board.max_moves if max_moves is None else max_moves
        succ = self.successors
        # Win and loss chance of the player to move; entry `size` is the game just won.
        win, loss = np.zeros(self.size + 1), np.zeros(self.size + 1)
        loss[-1] = 1
        for left in range(1, 2 * limit + 1):  # plies left; the very last belongs to `second`
            mover = second if left % 2 else first
            new_win = (mover * loss[succ]).sum(1)
            new_loss = (mover * win[succ]).sum(1)
            win[:-1], loss[:-1] = new_win, new_loss
        start = self.index(1, 1)
        return Match(float(win[start]), float(loss[start]), float(1 - win[start] - loss[start]))


class AgainstGame:
    """Learning against a fixed opponent, the notebook's setting: +99 win, -101 loss, -1 a move.

    ``player`` is the opponent's table (default: the rule player); a share ``noise`` of its moves
    is random on top. ``starter`` is 'agent', 'opponent' or None for a coin toss.
    """

    n_actions = 6
    sign = 1

    def __init__(self, duel, player=None, noise=0.2, starter=None):
        self.duel, self.noise, self.starter = duel, noise, starter
        player = duel.rule_player() if player is None else np.asarray(player)
        self._weights = player.tolist()
        self._sure = [row.index(1) if 1 in row else None for row in self._weights]
        self.n_states, self.max_moves = duel.size, duel.board.max_moves
        self.rng = None
        self.me = self.other = 1
        self.moves = 0

    def seed(self, seed):
        self.rng = random.Random(seed)

    def reset(self):
        self.me = self.other = 1
        self.moves = 0
        if (self.rng.random() < 0.5) if self.starter is None else self.starter == "opponent":
            self._reply()
        return self.duel.index(self.me, self.other)

    def _reply(self):
        if self.rng.random() < self.noise:
            action = self.rng.randrange(6)
        else:
            position = self.duel.index(self.other, self.me)
            action = self._sure[position]
            if action is None:
                action = self.rng.choices(range(6), self._weights[position])[0]
        self.other, self.me = self.duel.move(self.other, self.me, action + 1)

    def step(self, action):
        self.moves += 1
        n = self.duel.n
        self.me, self.other = self.duel.move(self.me, self.other, action + 1)
        if self.me < n:
            self._reply()
        state = self.duel.index(self.me, self.other)
        if self.me == n:
            return state, 99.0, True, False
        if self.other == n:
            return state, -101.0, True, False
        return state, -1.0, False, self.moves >= self.max_moves


class SelfPlayGame:
    """Both seats are played from one table: the next state is what the opponent sees, so its
    value counts against the mover (``sign = -1``). Winning pays 1."""

    n_actions = 6
    sign = -1

    def __init__(self, duel):
        self.duel = duel
        self.n_states, self.max_moves = duel.size, 2 * duel.board.max_moves
        self.rng = None
        self.me = self.other = 1
        self.moves = 0

    def seed(self, seed):
        self.rng = random.Random(seed)

    def reset(self):
        self.me = self.other = 1
        self.moves = 0
        return self.duel.index(1, 1)

    def step(self, action):
        self.moves += 1
        mine, theirs = self.duel.move(self.me, self.other, action + 1)
        if mine == self.duel.n:
            return self.duel.index(mine, theirs), 1.0, True, False
        self.me, self.other = theirs, mine
        return self.duel.index(theirs, mine), 0.0, False, self.moves >= self.max_moves


def train_against(duel, player=None, noise=0.2, *, alpha=0.05, **options) -> Run:
    """Q-learning against a fixed player. ``options`` are those of ``tabular.train``; the learned
    player is ``duel.from_actions(run.policy)``."""
    return train(AgainstGame(duel, player, noise), alpha=alpha, **options)


def self_play(duel, *, alpha=1.0, eps_end=0.1, **options) -> Run:
    """Q-learning against itself. ``options`` are those of ``tabular.train``; a move budget
    counts the moves of both seats."""
    return train(SelfPlayGame(duel), alpha=alpha, eps_end=eps_end, **options)
