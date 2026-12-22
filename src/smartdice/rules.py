"""Players that see only what a network on unseen boards sees: the squares just ahead."""

import numpy as np

from .board import BRIEF, DICE, GAMMA, tables, transition
from .exact import value_iteration


def furthest(board) -> np.ndarray:
    """On each square the first die that lands highest, after ladders and snakes."""
    best = [row.index(max(row)) for row in tables(board).next]
    return np.array(best + [0])


class ViewPlanner:
    """Plans exactly inside the next ``view`` squares and guesses the rest from training boards.

    No snake or ladder is assumed to start outside the view. A square beyond it is worth the
    average optimal value of that square number over the training boards. The squares behind are
    planned too, as if they had no snakes or ladders. (Giving them the average as well makes the
    planner walk into the same snake again and again, because behind looks better than ahead.)
    """

    def __init__(self, boards, view=12, rewards=BRIEF, gamma=GAMMA):
        if len({b.n for b in boards}) != 1:
            raise ValueError("training boards must have the same size")
        self.n, self.view = boards[0].n, view
        self.rewards, self.gamma = rewards, gamma
        values = [value_iteration(b, rewards, gamma).max(1) for b in boards]
        self.outside = np.mean(values, axis=0)  # outside[square - 1]; 0 at the goal

    def policy(self, board) -> np.ndarray:
        """One action per square of a board of the training size."""
        return np.array([self.action(board, square) for square in range(1, board.n)] + [0])

    def action(self, board, square: int) -> int:
        """The die to roll on ``square``, using only the jumps within ``view`` squares ahead."""
        if board.n != self.n:
            raise ValueError(f"planner was built for {self.n} squares")
        nxt, reward, ahead, beyond = self._window(board, square)
        return _solve_window(nxt, reward, ahead, beyond, self.gamma)

    def _window(self, board, here):
        """The small decision problem in sight. Its states are ``here`` (state 0), the visible
        squares one can stand on and those behind. A move leads to state ``nxt`` (-1: no state,
        or finished) and collects ``reward`` now plus, if it leaves the states, the guessed value
        ``beyond``."""
        last = min(here + self.view, self.n - 1)
        in_view = [s for s in range(here + 1, last + 1) if s not in board.jumps]
        squares = [here, *in_view, *range(1, here)]
        state = {square: i for i, square in enumerate(squares)}
        nxt = np.full((len(squares), 6), -1)
        reward, beyond = np.zeros((len(squares), 6)), np.zeros((len(squares), 6))
        for i, square in enumerate(squares):
            for die in DICE:
                target = square + die
                if target < self.n and not here < target <= here + self.view:  # unseen
                    new, r, done = target, self.rewards.normal, False
                else:
                    new, r, done, _ = transition(board, square, die, self.rewards)
                reward[i, die - 1] = r
                if not done:
                    nxt[i, die - 1] = state.get(new, -1)
                    beyond[i, die - 1] = 0 if new in state else self.outside[new - 1]
        return nxt, reward, nxt >= 0, beyond


def _solve_window(nxt, reward, ahead, beyond, gamma) -> int:
    """Best first action of the window problem, by policy iteration (exact, a few small solves)."""
    size = len(nxt)
    rows = np.arange(size)
    gain = reward + gamma * beyond
    pick = gain.argmax(1)
    while True:
        move = np.zeros((size, size))
        inside = ahead[rows, pick]
        move[rows[inside], nxt[rows, pick][inside]] = 1
        value = np.linalg.solve(np.eye(size) - gamma * move, gain[rows, pick])
        q = gain + gamma * np.where(ahead, value[nxt], 0)
        better = q.max(1) > q[rows, pick] + 1e-9
        if not better.any():
            return int(np.argmax(q[0] >= q[0].max() - 1e-9))
        pick = np.where(better, q.argmax(1), pick)
