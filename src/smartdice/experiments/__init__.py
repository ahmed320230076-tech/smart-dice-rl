"""The experiments, one module per question.

``EXPERIMENTS[key](cfg)`` returns {file name: DataFrame}. No key reads what another one wrote, so
they can run side by side.
"""

from . import duel, learners, learning_rate, loops, noise, notebook, random_dice, rewards, unseen
from .common import Config, quick_config

__all__ = ["EXPERIMENTS", "Config", "quick_config"]

EXPERIMENTS = {
    "main": learners.main,
    "learning_rate": learning_rate.learning_rate,
    "loops": loops.loops,
    "rewards": rewards.rewards,
    "unseen": unseen.unseen,
    "duel": duel.duel,
    "noise": noise.noise,
    "random_dice": random_dice.random_dice,
    "reproduce": notebook.reproduce,
}
