"""Gymnasium environments. Each one wraps a game of ``tabular`` or ``duel``, so a table learner
and a network play by the same rules and the same random numbers.

Importing ``smartdice`` registers them as ``smartdice/SmartDice-v0``, ``RandomDice-v0``,
``BoardView-v0`` and ``Duel-v0``.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .board import BOARDS, BRIEF
from .duel import AgainstGame, Duel
from .tabular import ChangingBoardsGame, DiceGame, SoloGame

VIEW = 12


class _GameEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, game):
        super().__init__()
        self.game = game
        self.action_space = spaces.Discrete(game.n_actions)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None or self.game.rng is None:
            self.game.seed(seed)
        return self._observe(self.game.reset()), {}

    def step(self, action):
        state, reward, terminated, truncated = self.game.step(int(action))
        return self._observe(state), float(reward), terminated, truncated, {}

    def _observe(self, state):
        return state


class SmartDiceEnv(_GameEnv):
    """Choose the die. Observation: square - 1."""

    def __init__(self, board=BOARDS[30], rewards=BRIEF, random_start=False):
        super().__init__(SoloGame(board, rewards, random_start=random_start))
        self.observation_space = spaces.Discrete(board.n)


class RandomDiceEnv(_GameEnv):
    """The environment rolls; choose among ``actions``. Observation: ``board.dice_state``."""

    def __init__(self, board=BOARDS[30], actions=("move", "pass"), shields=0, rewards=BRIEF):
        super().__init__(DiceGame(board, actions, shields, rewards))
        self.observation_space = spaces.Discrete(self.game.n_states)


def view_features(board, square: int, view: int = VIEW) -> np.ndarray:
    """What the player sees: square / n, then for each of the next ``view`` squares whether it
    exists, whether it is the goal, and how far its snake or ladder carries (/ 12)."""
    seen = [square / board.n]
    for s in range(square + 1, square + view + 1):
        seen += [float(s <= board.n), float(s == board.n), (board.jumps.get(s, s) - s) / 12.0]
    return np.array(seen, np.float32)


def view_observations(board, view: int = VIEW) -> np.ndarray:
    """``view_features`` of every square, to turn a network into a policy for this board."""
    return np.stack([view_features(board, s, view) for s in range(1, board.n + 1)])


class BoardViewEnv(_GameEnv):
    """A board drawn from ``boards`` every episode. Observation: ``view_features``."""

    def __init__(self, boards=(BOARDS[30],), view=VIEW, rewards=BRIEF):
        super().__init__(ChangingBoardsGame(list(boards), rewards))
        self.view = view
        self.observation_space = spaces.Box(-10, 10, (1 + 3 * view,), np.float32)

    def _observe(self, state):
        return view_features(self.game.board, state + 1, self.view)


class DuelEnv(_GameEnv):
    """The race against a fixed opponent (see ``duel.AgainstGame``). Observation:
    ``Duel.index(me, other)``; ``info['won']`` is set when a game is decided."""

    def __init__(self, board=BOARDS[50], opponent=None, noise=0.2, starter=None):
        super().__init__(AgainstGame(Duel(board), opponent, noise, starter))
        self.observation_space = spaces.Discrete(self.game.n_states)

    def step(self, action):
        state, reward, terminated, truncated, info = super().step(action)
        if terminated:
            info["won"] = reward > 0
        return state, reward, terminated, truncated, info


for _name in ("SmartDice", "RandomDice", "BoardView", "Duel"):
    gym.register(id=f"smartdice/{_name}-v0", entry_point=f"smartdice.envs:{_name}Env")
