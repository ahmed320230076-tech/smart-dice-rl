"""Who wins the two-player race, and how well do learned players keep what perfect play
would secure? Key ``duel``.
"""

import numpy as np
import pandas as pd

from ..board import BOARDS
from ..duel import Duel, self_play, train_against
from .common import Config


def kept(duel: Duel) -> np.ndarray:
    """Shape (size, 6): does this die keep the solved result of the position?"""
    label = duel.solve().label
    return -np.append(label, -1)[duel.successors] == label[:, None]


def reachable(duel: Duel) -> np.ndarray:
    """The positions that some game from the start can reach. The others, for example with a piece
    on a ladder foot, never occur, so no learner ever visits them."""
    start = duel.index(1, 1)
    seen, todo = {start}, [start]
    while todo:
        for nxt in duel.successors[todo.pop()]:
            if nxt < duel.size and int(nxt) not in seen:
                seen.add(int(nxt))
                todo.append(int(nxt))
    return np.array(sorted(seen))


def keep_shares(duel: Duel, player: np.ndarray) -> dict:
    """In which share of the positions does the player keep the solved result? Over all running
    positions and over those a game can reach; "matter" counts only the positions where some die
    keeps the result and another does not."""
    keeps = kept(duel)
    out = {}
    groups = (("all", [duel.index(*p) for p in duel.positions]), ("reachable", reachable(duel)))
    for name, rows in groups:
        rows = np.asarray(rows)
        hit = (player[rows] * keeps[rows]).sum(1)
        matter = keeps[rows].any(1) & ~keeps[rows].all(1)
        out |= {
            f"keeps_{name}": hit.mean(),
            f"keeps_{name}_matter": hit[matter].mean(),
            f"{name}_positions": len(rows),
            f"{name}_matter_positions": int(matter.sum()),
        }
    return out


def seats(duel: Duel, player, opponent) -> dict:
    """``player``'s chances in each seat against ``opponent``."""
    first = duel.match(player, opponent)
    second = duel.match(opponent, player)
    return {
        "first": {"win": first.first, "nobody": first.nobody, "loss": first.second},
        "second": {"win": second.second, "nobody": second.nobody, "loss": second.first},
    }


def learned_players(duel: Duel, cfg: Config, seed: int) -> dict:
    games = dict(episodes=cfg.duel_games, seed=seed)
    return {
        "Q vs rule": duel.from_actions(train_against(duel, **games).policy),
        "Self-play, rate 1.0": duel.from_actions(self_play(duel, alpha=1.0, **games).policy),
        "Self-play, rate 0.1": duel.from_actions(self_play(duel, alpha=0.1, **games).policy),
    }


def duel(cfg: Config) -> dict:
    solutions, matches, keeps = [], [], []
    for n, board in BOARDS.items():
        race = Duel(board)
        label, plies = race.solve()
        start = race.index(1, 1)
        solutions.append(
            {
                "board": n,
                "first_player": {1: "wins", 0: "draw", -1: "loses"}[int(label[start])],
                "plies": int(plies[start]),
                **race.counts(),
                "reachable": len(reachable(race)),
            }
        )
        opponents = {"rule": race.rule_player(0.2), "perfect": race.perfect_player()}

        def add(name, seed, player, n=n, race=race, opponents=opponents):
            for opponent, table in opponents.items():
                for seat, chances in seats(race, player, table).items():
                    row = {"board": n, "player": name, "seed": seed, "opponent": opponent}
                    matches.append(row | {"seat": seat} | chances)
            keeps.append({"board": n, "player": name, "seed": seed} | keep_shares(race, player))

        for name, player in (
            ("Random", race.random_player()),
            ("Rule, no noise", race.rule_player(0.0)),
            ("Fastest solo route", race.solo_player()),
        ):
            add(name, 0, player)
        for seed in range(cfg.duel_seeds):
            for name, player in learned_players(race, cfg, seed).items():
                add(name, seed, player)
            print(f"duel: board {n} seed {seed} done", flush=True)
        add("Perfect player", 0, opponents["perfect"])
    return {
        "duel_solution.csv": pd.DataFrame(solutions),
        "duel.csv": pd.DataFrame(matches),
        "duel_keeps.csv": pd.DataFrame(keeps),
    }
