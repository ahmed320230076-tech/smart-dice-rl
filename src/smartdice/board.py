"""The game: boards, rewards, the move rule and playing a policy.

Squares are numbered 1..n and an action is ``dice - 1`` (0..5). A policy is a sequence with one
action per square, ``policy[square - 1]``. Only this module knows how a die moves a piece; every
table, solver and environment is built from ``transition``.
"""

import random
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

GAMMA = 0.95
DICE = range(1, 7)


@dataclass(frozen=True)
class Board:
    """n squares, plus ladders {foot: top} and snakes {head: tail}."""

    name: str
    n: int
    ladders: dict
    snakes: dict

    def __post_init__(self):
        ends = [*self.ladders, *self.ladders.values(), *self.snakes, *self.snakes.values()]
        if len(ends) != len(set(ends)):
            raise ValueError("snake and ladder end points must not overlap")
        if not all(1 < end < self.n for end in ends):
            raise ValueError("square 1 and the goal must stay free")
        if not all(foot < top for foot, top in self.ladders.items()):
            raise ValueError("ladders go up")
        if not all(head > tail for head, tail in self.snakes.items()):
            raise ValueError("snakes go down")

    @cached_property
    def jumps(self) -> dict:
        return {**self.ladders, **self.snakes}

    @property
    def max_moves(self) -> int:
        """A game is lost after this many moves."""
        return self.n // 2


@dataclass(frozen=True)
class Rewards:
    goal: float = 100
    ladder: float = 20
    normal: float = -1
    snake: float = -20
    invalid: float = -10


BRIEF = Rewards()
STEP_COST = Rewards(ladder=-1, snake=-1)
SPARSE = Rewards(ladder=0, normal=0, snake=0, invalid=0)


def transition(board: Board, square: int, dice: int, rewards: Rewards = BRIEF):
    """(square, dice) -> (new square, reward, done, event). Overshooting the goal stays put."""
    target = square + dice
    if target > board.n:
        return square, rewards.invalid, False, "invalid"
    if target == board.n:
        return target, rewards.goal, True, "goal"
    if target in board.ladders:
        return board.ladders[target], rewards.ladder, False, "ladder"
    if target in board.snakes:
        return board.snakes[target], rewards.snake, False, "snake"
    return target, rewards.normal, False, "normal"


class Tables(NamedTuple):
    """``transition`` as plain lists, ``[square - 1][action]`` for squares 1..n-1."""

    next: list
    reward: list
    done: list


def tables(board: Board, rewards: Rewards = BRIEF, bonus: Callable | None = None) -> Tables:
    """Precomputed moves. ``bonus(square, new_square, done)`` is added to the reward."""
    out = Tables([], [], [])
    for square in range(1, board.n):
        moves = [transition(board, square, d, rewards) for d in DICE]
        out.next.append([new for new, _, _, _ in moves])
        out.done.append([done for _, _, done, _ in moves])
        out.reward.append(
            [r + (bonus(square, new, done) if bonus else 0) for new, r, done, _ in moves]
        )
    return out


def reward_designs(board: Board, gamma: float = GAMMA) -> dict:
    """The notebook's five reward designs, as name -> (rewards, bonus) for ``tables``."""

    def potential(square, new, done):
        phi = 100 / board.n
        return (0 if done else gamma * phi * new) - phi * square

    def progress(square, new, done):
        return 2 * max(0, new - square)

    return {
        "Initial": (BRIEF, None),
        "Step cost": (STEP_COST, None),
        "Sparse": (SPARSE, None),
        "Potential shaping": (STEP_COST, potential),
        "Naive progress": (STEP_COST, progress),
    }


@dataclass
class Game:
    """One played game. ``disc`` is the discounted return, ``reward`` the plain sum."""

    success: bool
    moves: int
    reward: float
    disc: float
    path: list
    events: list


def play(board, policy, start=1, rewards=BRIEF, gamma=GAMMA, max_moves=None) -> Game:
    """Play until the goal or the move limit (default n // 2).

    ``policy`` is one action per square, or one such row per move number
    (``policy[move][square - 1]``) for a player who sees the clock.
    """
    limit = board.max_moves if max_moves is None else max_moves
    clocked = hasattr(policy[0], "__len__")
    game = Game(False, 0, 0, 0.0, [start], [])
    square = start
    while not game.success and game.moves < limit:
        row = policy[game.moves] if clocked else policy
        square, r, game.success, event = transition(
            board, square, int(row[square - 1]) + 1, rewards
        )
        game.disc += gamma**game.moves * r
        game.reward += r
        game.moves += 1
        game.path.append(square)
        game.events.append(event)
    return game


def goal_reachable(board: Board) -> bool:
    """Can any dice sequence lead from square 1 to the goal?"""
    seen, todo = {1}, [1]
    while todo:
        square = todo.pop()
        for d in DICE:
            new, _, done, _ = transition(board, square, d)
            if done:
                return True
            if new not in seen:
                seen.add(new)
                todo.append(new)
    return False


def random_board(n, snakes, ladders, rng: random.Random, snake_heads=None) -> Board:
    """A random solvable board. The calls on ``rng`` are the notebook's, in its order.

    ``snake_heads=(lo, hi)`` restricts where the snakes' heads are.
    """
    while True:
        free, up, down = set(range(2, n)), {}, {}
        kinds = ["L"] * ladders + ["S"] * snakes
        rng.shuffle(kinds)
        for kind in kinds:
            lo, hi = snake_heads if (kind == "S" and snake_heads) else (2, n - 1)
            for _ in range(200):
                high = rng.randint(lo, hi)
                low = high - rng.randint(4, max(12, n // 4))
                if low in free and high in free:
                    free -= {low, high}
                    if kind == "L":
                        up[low] = high
                    else:
                        down[high] = low
                    break
        board = Board("random", n, up, down)
        if len(up) == ladders and len(down) == snakes and goal_reachable(board):
            return board


def dice_state(square: int, roll: int, shields: int) -> int:
    """Random-dice state (square, rolled value, shields left 0 or 1) as one integer in [0, 12 n)."""
    return ((square - 1) * 6 + roll - 1) * 2 + shields


def dice_outcome(board, square, roll, shields, action: str, rewards: Rewards = BRIEF):
    """Random dice, after the roll: (new square, shields, reward, done).

    'move' moves by the roll, 'pass' loses the turn, 'shield' moves but, if the target is a
    snake's head and a shield is left, spends it and stays on the head.
    """
    if action == "pass":
        return square, shields, rewards.normal, False
    if action == "shield" and shields and square + roll in board.snakes:
        return square + roll, shields - 1, rewards.normal, False
    new, r, done, _ = transition(board, square, roll, rewards)
    return new, shields, r, done


BOARDS = {
    30: Board("Experiment 1", 30, ladders={3: 12, 8: 17, 15: 24}, snakes={14: 5, 21: 9, 28: 18}),
    50: Board(
        "Experiment 2",
        50,
        ladders={3: 15, 13: 24, 14: 22, 23: 27, 29: 39},
        snakes={16: 7, 19: 10, 33: 26, 40: 31, 49: 44},
    ),
    100: Board(
        "Experiment 3",
        100,
        ladders={18: 25, 24: 45, 29: 42, 49: 54, 72: 94, 75: 81, 82: 97, 85: 90},
        snakes={8: 4, 33: 13, 52: 43, 65: 44, 69: 46, 73: 68, 77: 58, 84: 66},
    ),
}
TRAP = Board("Trap", 30, ladders={3: 9, 10: 16, 20: 26}, snakes={18: 2, 23: 13, 28: 21})
