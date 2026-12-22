"""Write what the web page needs from Python: ``python -m smartdice.export_web``.

``web/policies.js`` holds the learned players, one digit (the die minus 1) per state.
``web/fixtures.json`` holds answers from the Python rules and solvers; ``web/rules.test.mjs``
checks that the JavaScript port gives the same ones. The same command writes the same bytes.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from .board import BOARDS, BRIEF, GAMMA, STEP_COST, TRAP, random_board, transition
from .duel import DRAW, LOSS, WIN, Duel, self_play, train_against
from .exact import shortest_moves, value_iteration
from .tabular import SoloGame, train

WEB = Path(__file__).resolve().parents[2] / "web"
SEED = 0
# Solo: Q-learning with learning rate 1.0, with the move budgets of the main experiment.
SOLO_MOVES = {30: 15_000, 50: 25_000, 100: 40_000}
# Race: the notebook's number of games, as in the duel experiment, for both learned players.
DUEL_EPISODES = 60_000
TRANSITIONS = 200
RANDOM_BOARDS = [(100, 8)] * 10 + [(50, 5)] * 5 + [(30, 3)] * 5  # (squares, snakes = ladders)
HEADER = (
    '// Written by "python -m smartdice.export_web". Do not edit.\n'
    "// One digit per state: the die minus 1. Solo: square - 1. Race: (me - 1) * n + other - 1.\n"
)


def digits(actions) -> str:
    return "".join(str(int(a)) for a in actions)


def solo_policy(n: int) -> str:
    game = SoloGame(BOARDS[n])
    return digits(train(game, moves=SOLO_MOVES[n], alpha=1.0, seed=SEED).policy)


def rule_policy(n: int) -> str:
    return digits(train_against(Duel(BOARDS[n]), episodes=DUEL_EPISODES, seed=SEED).policy)


def self_play_policy(n: int) -> str:
    return digits(self_play(Duel(BOARDS[n]), episodes=DUEL_EPISODES, seed=SEED).policy)


TRAINERS = {"solo": solo_policy, "trained": rule_policy, "selfplay": self_play_policy}


def policies() -> dict:
    return {kind: {str(n): trainer(n) for n in BOARDS} for kind, trainer in TRAINERS.items()}


def policies_text(data: dict) -> str:
    body = json.dumps(data, indent=1)
    return f"{HEADER}globalThis.SmartDicePolicies = {body};\n"


def _route(board, policy) -> dict:
    """The squares visited from square 1 until the goal or the first repeated square."""
    squares, square = [1], 1
    while True:
        square, _, done, _ = transition(board, square, int(policy[square - 1]) + 1)
        repeated = square in squares
        squares.append(square)
        if done:
            return {"squares": squares, "loop_start": None}
        if repeated:
            return {"squares": squares, "loop_start": squares.index(square)}


def _solo_answer(board, rewards) -> dict:
    q = value_iteration(board, rewards, GAMMA)
    values = [round(float(v), 8) for v in q.max(1)]
    return {"values": values, **_route(board, q.argmax(1))}


def _transitions(board, rng) -> list:
    """Rows of (square, die, new square, reward, done, event)."""
    rows = []
    for _ in range(TRANSITIONS):
        square, die = rng.randrange(1, board.n), rng.randint(1, 6)
        rows.append([square, die, *transition(board, square, die, BRIEF)])
    return rows


def _board_entry(key, board, rng) -> dict:
    distance = shortest_moves(board)
    return {
        "key": key,
        "n": board.n,
        "ladders": board.ladders,
        "snakes": board.snakes,
        "transitions": _transitions(board, rng),
        "shortest": [distance.get(square) for square in range(1, board.n + 1)],
        "brief": _solo_answer(board, BRIEF),
        "step_cost": _solo_answer(board, STEP_COST),
    }


def _duel_entry(board) -> dict:
    duel = Duel(board)
    label, plies = duel.solve()
    letters = {WIN: "W", DRAW: "D", LOSS: "L"}
    perfect = (duel.perfect_player() > 0) @ (1 << np.arange(6))  # bit a set: die a + 1 is best
    return {
        "label": "".join(letters[int(v)] for v in label),
        "plies": [int(p) for p in plies],
        "rule": digits(duel.rule_player().argmax(1)),
        "perfect": [int(mask) for mask in perfect],
    }


def fixtures() -> dict:
    boards = [(str(n), board) for n, board in BOARDS.items()] + [("trap", TRAP)]
    for i, (n, jumps) in enumerate(RANDOM_BOARDS):
        boards.append((f"random-{i}", random_board(n, jumps, jumps, random.Random(SEED + i))))
    rng = random.Random(SEED)
    return {
        "gamma": GAMMA,
        "boards": [_board_entry(key, board, rng) for key, board in boards],
        "duel": {str(n): _duel_entry(board) for n, board in BOARDS.items()},
    }


def fixtures_text() -> str:
    return json.dumps(fixtures(), separators=(",", ":")) + "\n"


def write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {path.name}: {path.stat().st_size / 1024:.1f} KB")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=WEB, help="folder of the web page")
    out = parser.parse_args(argv).out
    write(out / "fixtures.json", fixtures_text())
    write(out / "policies.js", policies_text(policies()))


if __name__ == "__main__":
    main()
