"""Turn the saved CSV files into Markdown tables (results/summary.md and the README)."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

DEFINITIONS = """\
Definitions:

* **gap** = V*(1) - V_policy(1): the exact value of the perfect player minus that of the agent's
  greedy policy, from square 1, with no move limit, the course's rewards and gamma 0.95.
* **solved exactly**: gap below 1e-6. **near**: gap at most 1 % of V*(1).
* **wins**: reaches the goal within n // 2 moves on a board of n squares.
* **moves until near**: the first checkpoint from which every later one is near; "never" if the
  last one is not. It is measured against the true optimum, not against the agent's own plateau."""


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _f(value, digits: int = 2) -> str:
    if pd.isna(value):
        return "-"
    text = f"{value:.{digits}f}"
    return text[1:] if text.startswith("-") and float(text) == 0 else text  # no "-0.00"


def _pct(value, digits: int = 0) -> str:
    return "-" if pd.isna(value) else f"{100 * value:.{digits}f} %"


def _read(out: Path, name: str, **options) -> pd.DataFrame:
    return pd.read_csv(out / f"{name}.csv", **options)


LEARNERS = {  # name in main.csv -> name in the table
    "Q-learning 1.0": "Q-learning, rate 1.0",
    "Q-learning 0.2": "Q-learning, rate 0.2",
    "SARSA 0.2": "SARSA, rate 0.2",
    "DQN": "DQN",
    "A2C": "A2C",
    "PPO": "PPO",
    "Furthest": "Rule: go as far as you can",
}


def learners_table(out: Path) -> str:
    df = _read(out, "main")
    rows = []
    for learner, name in LEARNERS.items():
        g = df[df.learner == learner]
        rule = learner == "Furthest"
        cells = [name]
        for board in (30, 50, 100):
            solved = g[g.board == board].solved
            if rule:
                cells.append("yes" if solved.all() else "no")
            else:
                cells.append(f"{int(solved.sum())}/{len(solved)}")
        large = g[g.board == 100]
        median = np.median(large.moves_until_near.fillna(np.inf))
        until = "-" if rule else "never" if np.isinf(median) else f"{median:,.0f}"
        rows.append(cells + [_f(large.gap.mean()), until, _pct(g.wins.mean(), 1)])
    header = [
        "Player",
        "Perfect on 30 squares",
        "on 50",
        "on 100",
        "Average gap on 100",
        "Moves until near-perfect on 100",
        "Wins, all boards",
    ]
    return _table(header, rows)


def main_table(out: Path) -> str:
    df = _read(out, "main")
    rows = []
    for (board, learner), g in df.groupby(["board", "learner"], sort=False):
        budget = g.budget.iloc[0]
        exact_row = pd.isna(budget)
        if exact_row:
            until = "-"
        else:
            median = np.median(g.moves_until_near.fillna(np.inf))
            never = int(g.moves_until_near.isna().sum())
            until = ("never" if np.isinf(median) else f"{median:.0f}") + f" ({never} never)"
        solved = "-" if learner == "Random" else f"{int(g.solved.sum())}/{len(g)}"
        near = "-" if learner == "Random" else f"{int(g.near.sum())}/{len(g)}"
        rows.append(
            [
                str(board),
                learner,
                "-" if exact_row else f"{int(budget):,}",
                solved,
                near,
                _f(g.gap.mean(), 2),
                _pct(g.wins.mean(), 1),
                _f(g.moves.mean(), 1),
                _pct(g.wins_other_starts.mean(), 1),
                until,
            ]
        )
    header = [
        "Board",
        "Player",
        "Training moves",
        "Solved exactly",
        "Near",
        "Mean gap",
        "Wins",
        "Mean moves",
        "Wins from other starts",
        "Moves until near, median",
    ]
    note = (
        "Learners: the same number of moves each; tabular ones 20 seeds, networks 5 seeds. Mean "
        "moves is over the policies that reach the goal (for the random player: expected length "
        "of a game, a lost one counting as the full limit). The random player's gap and win "
        "chance are exact, not simulated."
    )
    return _table(header, rows) + "\n\n" + note


def _rate_rows(df: pd.DataFrame, keys: list[str], columns: list[tuple]) -> list[list[str]]:
    rows = []
    for key, g in df.groupby(keys, sort=False):
        g = g.set_index("train_moves")
        rows.append([str(k) for k in key] + [fmt(g[col][m]) for m, col, fmt in columns])
    return rows


def _pct1(value) -> str:
    return _pct(value, 1)


def learning_rate_table(out: Path) -> str:
    df = _read(out, "learning_rate")
    df = df[df.squares == 100]
    points = sorted(df.train_moves.unique())
    columns = [(m, "solved_share", _pct1) for m in points]
    columns += [(points[-1], "near_share", _pct1), (points[-1], "mean_gap", _f)]
    columns += [(points[-1], "win_share", _pct1), (points[-1], "perfect_win_share", _pct1)]
    header = ["Algorithm", "Rate"] + [f"Solved after {m:,} moves" for m in points]
    header += [f"Near after {points[-1]:,}", "Mean gap", "Wins", "Perfect player wins"]
    note = (
        f"{df.boards.max()} held-out random boards of 100 squares (8 snakes, 8 ladders), none "
        "dropped. One training run per board and setting; epsilon falls over the first 60 % of "
        "the longest budget, so the earlier columns are looks at a run that still explores. "
        "On some boards the perfect player for this reward circles and never wins (see the loops "
        'table). There "solved" means having learned to circle, and the last column is what '
        "the wins of a solved learner are."
    )
    return _table(header, _rate_rows(df, ["algorithm", "rate"], columns)) + "\n\n" + note


def learning_size_table(out: Path) -> str:
    df = _read(out, "learning_rate")
    df = df[(df.algorithm == "Q-learning") & df.rate.isin([0.2, 1.0])]
    df = df[df.train_moves == df.train_moves.max()].sort_values(["squares", "rate"])
    rows = [
        [
            str(r.squares),
            str(r.rate),
            str(r.boards),
            _pct(r.solved_share, 1),
            _pct(r.near_share, 1),
            _f(r.mean_gap),
            _pct(r.win_share, 1),
            _pct(r.perfect_win_share, 1),
        ]
        for r in df.itertuples()
    ]
    header = ["Squares", "Rate", "Boards", "Solved exactly", "Near", "Mean gap", "Wins"]
    header += ["Perfect player wins"]
    return _table(header, rows) + f"\n\nQ-learning after {df.train_moves.iloc[0]:,} moves."


def learning_dice_table(out: Path) -> str:
    df = _read(out, "learning_rate_dice")
    points = sorted(df.train_moves.unique())
    rows = []
    for rate, g in df.groupby("rate", sort=False):
        g = g.set_index("train_moves")
        rows.append(
            [str(rate)]
            + [_pct(g.mean_share[m], 1) for m in points]
            + [_pct(g.worst_share[points[-1]], 1)]
        )
    header = ["Rate"] + [f"{m:,} moves" for m in points] + [f"Worst board at {points[-1]:,}"]
    note = (
        f"Random dice with the choice to pass, {df.boards.max()} held-out boards of 50 squares: "
        "the exact value of the learned policy as a share of the exact optimum (mean over "
        f"boards). The smallest optimum is {df.smallest_optimum.min():.1f}."
    )
    return _table(header, rows) + "\n\n" + note


def board_change_table(out: Path) -> str:
    df = _read(out, "board_change")
    first, last = df.episode.min(), df.episode.max()
    rows = []
    for (rate, table), g in df.groupby(["rate", "table"], sort=False):
        g = g.set_index("episode").share
        rows.append([str(rate), f"{table} table", _pct(g[first]), _pct(g[last])])
    header = ["Rate", "Starts from", "Right after the change", f"After {last} episodes"]
    note = (
        f"{df.pairs.max()} pairs of 50-square boards, the notebook's setting. Return as a share "
        "of the optimum. The boards come from `safe_board`, which drops boards on which the "
        "perfect player circles."
    )
    return _table(header, rows) + "\n\n" + note


def loops_table(out: Path) -> str:
    df = _read(out, "loops")
    gammas = sorted(df.gamma.unique())
    rows = []
    bonus = df[df.reward == "ladder bonus"]
    for value, g in bonus.groupby("bonus"):
        g = g.set_index("gamma")
        rows.append(
            [f"{value:g}"] + [f"{g.never_finish[x]} ({_pct(g.share[x], 1)})" for x in gammas]
        )
    step = df[df.reward == "step cost"].set_index("gamma")
    rows.append(
        ["step cost"] + [f"{step.never_finish[x]} ({_pct(step.share[x], 1)})" for x in gammas]
    )
    header = ["Points per ladder"] + [f"gamma {x:g}" for x in gammas]
    calls = df.closest_call[df.closest_call.abs() >= 1e-6]
    note = (
        f"Boards (of {df.boards.max()} random boards of 100 squares, 8 snakes and 8 ladders) on "
        "which the perfect player for that reward never reaches the goal. Every such case was "
        "confirmed by playing 5,000 moves. Ties (a finishing and a circling route worth the same "
        f"to within 1e-6, among single-die changes): {int(df.ties.sum())}; the closest call "
        f"that is not a tie: {_f(calls.min(), 6)} points of value."
    )
    proof = (
        "Why the step cost cannot loop: every move that does not reach the goal costs 1, so "
        "circling for ever is worth -1 / (1 - gamma). A route that reaches the goal in k moves "
        "is worth 100 gamma^(k-1) - (1 - gamma^(k-1)) / (1 - gamma), which is larger for every "
        "k. So from any square that can reach the goal, the perfect player finishes."
    )
    return _table(header, rows) + "\n\n" + note + "\n\n" + proof


def loop_agents_table(out: Path) -> str:
    agents = _read(out, "loops_agents")
    clock = _read(out, "loops_clock")
    rows = []
    for reward, g in agents.groupby("reward", sort=False):
        per_board = g.groupby("board_seed").wins.mean()
        rows.append(
            [
                reward,
                str(g.board_seed.nunique()),
                str(len(g)),
                _pct(g.finishes.mean(), 1),
                _pct(g.wins.mean(), 1),
                _f(g.extra_moves[g.wins == 1].mean(), 1),
                str(int((per_board == 0).sum())),
            ]
        )
    header = [
        "Q-learning (rate 1.0) trained with",
        "Boards",
        "Runs",
        "Finishes",
        "Wins",
        "Extra moves when it wins",
        "Boards where no run wins",
    ]
    late = clock[clock.wins == 1].extra_moves
    note = (
        "On the boards where the perfect player circles (20 points per ladder, gamma 0.95). "
        f"A player who also sees the moves left (`clock_optimum`) wins on {int(clock.wins.sum())} "
        f"of {len(clock)} of these boards and needs on average {_f(late.mean(), 1)} moves more "
        f"than the fewest possible (largest: {_f(late.max(), 0)})."
    )
    return _table(header, rows) + "\n\n" + note


def circles_table(out: Path) -> str:
    df = _read(out, "loops_circles")
    rows = [
        [
            r.board,
            " -> ".join(str(r.circle).split()),
            _f(r.lap_reward, 0),
            _f(r.value, 2),
            _f(r.no_snake_value, 2),
            _f(r.no_snake_moves, 0),
        ]
        for r in df.itertuples()
    ]
    header = [
        "Board",
        "Circle of the perfect player",
        "Points per lap",
        "Value of circling",
        "Value of the best route without snakes",
        "Its moves",
    ]
    return _table(header, rows)


def rewards_table(out: Path) -> str:
    df = _read(out, "rewards")
    exact = _read(out, "rewards_exact").set_index(["board", "design"])
    rows = []
    for r in df.itertuples():
        e = exact.loc[(r.board, r.design)]
        rows.append(
            [
                r.board,
                r.design,
                str(r.rate),
                _pct(r.win_share),
                _f(r.mean_moves, 1),
                _pct(r.shortest_share),
                "never" if pd.isna(r.median_until) else f"{r.median_until:,.0f}",
                "never" if pd.isna(r.median_until_within_3) else f"{r.median_until_within_3:,.0f}",
                "finishes" if e.finishes else "circles",
            ]
        )
    header = [
        "Board",
        "Reward design",
        "Rate",
        "Wins",
        "Moves when it wins",
        "Ends on a shortest route",
        "Moves until shortest, median",
        "Moves until within 3 of shortest, median",
        "Exact optimum of the design",
    ]
    note = (
        f"Q-learning, {df.seeds.max()} seeds. All designs are judged by moves to the goal, not by "
        'their own points. "never": fewer than half of the seeds settle on a shortest route.'
    )
    return _table(header, rows) + "\n\n" + note


def _signed(value) -> str:
    text = f"{value:+.1f}"
    return "0.0" if float(text) == 0 else text


def unseen_table(out: Path) -> str:
    df = _read(out, "unseen")
    pools = _read(out, "unseen_pools")
    paired = _read(out, "unseen_paired").set_index("agent")
    rows = []
    for agent, g in df.groupby("agent", sort=False):
        seeds = len(g)
        span = f" ({_pct(g.share.min(), 1)} to {_pct(g.share.max(), 1)})" if seeds > 1 else ""
        against = "-"
        if agent in paired.index:
            p = paired.loc[agent]
            against = f"{_signed(p.difference)} [{_signed(p.low)}, {_signed(p.high)}]"
        rows.append(
            [
                agent,
                str(seeds),
                _pct(g.share.mean(), 1) + span,
                _f(g.mean_gap.mean(), 2),
                _pct(g.win_share.mean(), 1),
                _f(g.mean_moves.mean(), 2),
                f"{g.better_than_furthest.mean():.0f} / {g.worse_than_furthest.mean():.0f}",
                against,
            ]
        )
    header = [
        "Player",
        "Seeds",
        "Share of the optimal return",
        "Mean gap",
        "Wins",
        "Moves",
        "Boards better / worse than furthest",
        "Difference to furthest, points [95 % interval]",
    ]
    train, test = pools[pools.role == "train"], pools[pools.role == "test"]
    note = (
        f"Trained on {train.boards.sum()} boards, tested on {test.boards.sum()} boards seen by "
        "nobody during training, 50 squares, 5 snakes and 5 ladders. Both sets are the "
        "notebook's: `safe_board` drops boards on which the perfect player circles "
        f"({train.dropped.sum()} dropped among the training draws, {test.dropped.sum()} among "
        "the test draws). Share of the optimal return is the mean discounted return within the "
        "move limit divided by the mean of the perfect player's, as in the notebook; the gap "
        "has no move limit. `furthest` looks 6 squares ahead and learns nothing. The "
        "difference to it is paired by board (mean over seeds), in points of the optimal return; "
        "the interval is a bootstrap over boards, so it covers the choice of boards, not the luck "
        "of training."
    )
    return _table(header, rows) + "\n\n" + note


def duel_solution_table(out: Path) -> str:
    df = _read(out, "duel_solution")
    rows = [
        [
            str(r.board),
            r.first_player,
            str(r.plies) if r.first_player != "draw" else "-",
            f"{r.win:,}",
            f"{r.loss:,}",
            f"{r.draw:,}",
            f"{r.reachable:,}",
        ]
        for r in df.itertuples()
    ]
    header = [
        "Board",
        "First player, perfect play",
        "Plies",
        "Positions won",
        "lost",
        "drawn",
        "Reachable from the start",
    ]
    note = (
        "The race without a move limit, solved by retrograde analysis. The perfect player wins "
        "as fast as it can, else keeps the draw, else loses as slowly as it can. It never loses "
        "a game it can avoid losing, but it does not try to exploit a weak player, so it can "
        "win less often against the rule than a specialist does."
    )
    return _table(header, rows) + "\n\n" + note


def duel_table(out: Path) -> str:
    df = _read(out, "duel")
    keys = ["board", "player", "opponent"]
    rows = []
    for key, g in df.groupby(keys, sort=False):
        cells = [str(k) for k in key]
        for seat in ("first", "second"):
            s = g[g.seat == seat]
            cells.append(
                f"{_pct(s.win.mean(), 1)} / {_pct(s.nobody.mean(), 1)} / {_pct(s.loss.mean(), 1)}"
            )
        rows.append(cells)
    header = [
        "Board",
        "Player",
        "Against",
        "Moving first: win / nobody / loss",
        "Moving second: win / nobody / loss",
    ]
    note = (
        'Exact chances, with n // 2 moves each. "rule": wins if it can, else captures, else '
        "moves to the highest square, with 20 % random moves. Learned players: mean of "
        f"{df.seed.nunique()} seeds."
    )
    return _table(header, rows) + "\n\n" + note


def duel_keeps_table(out: Path) -> str:
    df = _read(out, "duel_keeps")
    rows = [
        [
            str(board),
            player,
            _pct(g.keeps_reachable.mean(), 1),
            _pct(g.keeps_reachable_matter.mean(), 1),
            _pct(g.keeps_all.mean(), 1),
            f"{g.reachable_matter_positions.iloc[0]:,} of {g.reachable_positions.iloc[0]:,}",
        ]
        for (board, player), g in df.groupby(["board", "player"], sort=False)
    ]
    header = [
        "Board",
        "Player",
        "Keeps the solved result, reachable positions",
        "reachable ones where the die matters",
        "all positions",
        "Reachable positions where the die matters",
    ]
    note = (
        '"Keeps" means the chosen die does not turn a won position into a drawn or lost one, or '
        'a drawn one into a lost one (race without a move limit). "All positions" also counts '
        "positions no game can reach (a piece on a ladder foot or a snake head), which no "
        "learner ever visits."
    )
    return _table(header, rows) + "\n\n" + note


def noise_table(out: Path) -> str:
    df = _read(out, "noise")
    differ = _read(out, "noise_differ")
    rows = []
    for (board, learner), g in df.groupby(["board", "learner"], sort=False):
        rows.append(
            [
                str(board),
                learner,
                _f(g.clean.mean(), 1),
                _f(g.best_clean.iloc[0], 1),
                _f(g.noisy.mean(), 1),
                _f(g.best_noisy.iloc[0], 1),
            ]
        )
    header = [
        "Board",
        "Learner",
        "Value without noise",
        "Optimum without noise",
        "Value with 40 % random dice",
        "Optimum with noise",
    ]
    squares = "; ".join(
        f"board {b}: {g.squares_differ.mean():.0f}" for b, g in differ.groupby("board")
    )
    note = (
        f"Trained for ever with 40 % random dice from random squares, {df.seed.nunique()} seeds; "
        "exact values from square 1. Squares on which Q-learning 0.1 and SARSA 0.1 choose a "
        f"different die (mean): {squares}."
    )
    return _table(header, rows) + "\n\n" + note


def random_dice_table(out: Path) -> str:
    df = _read(out, "random_dice").fillna({"accepts": ""})
    rows = []
    for (board, variant, policy), g in df.groupby(["board", "variant", "policy"], sort=False):
        accepts = (
            " / ".join(sorted({a or "none" for a in g.accepts}))
            if variant == "one shield" and policy in ("Q-learning", "Exact optimum")
            else "-"
        )
        rows.append(
            [
                str(board),
                variant,
                policy,
                str(len(g)),
                _f(g.value.mean(), 2),
                _pct(g.win.mean(), 1),
                _f(g.moves.mean(), 1),
                accepts,
            ]
        )
    header = [
        "Board",
        "Variant",
        "Policy",
        "Seeds",
        "Value of square 1",
        "Wins",
        "Moves",
        "Snakes accepted to save the shield",
    ]
    return _table(header, rows)


def td_table(out: Path) -> str:
    df = _read(out, "td")
    rows = [
        [
            str(board),
            _f(g.td_value.mean(), 1),
            f"{_f(g.td_value.min(), 1)} to {_f(g.td_value.max(), 1)}",
            _f(g.exact_value.iloc[0], 1),
        ]
        for board, g in df.groupby("board", sort=False)
    ]
    header = ["Board", "TD(0), mean", "range over seeds", "Exact"]
    return _table(header, rows)


def reproduce_table(out: Path) -> str:
    df = _read(out, "reproduce", dtype=str)
    rows = [
        [r.quantity, r.notebook, r.now, "yes" if r.match == "1" else "no"] for r in df.itertuples()
    ]
    matched = int((df.match == "1").sum())
    table = _table(["Quantity", "Notebook", "Now", "Match"], rows)
    return f"{matched} of {len(df)} printed notebook numbers are reproduced.\n\n{table}"


SECTIONS = {
    "learners": learners_table,
    "main": main_table,
    "learning_rate": learning_rate_table,
    "learning_rate_sizes": learning_size_table,
    "learning_rate_dice": learning_dice_table,
    "board_change": board_change_table,
    "loops": loops_table,
    "loops_agents": loop_agents_table,
    "loops_circles": circles_table,
    "rewards": rewards_table,
    "unseen": unseen_table,
    "duel_solution": duel_solution_table,
    "duel": duel_table,
    "duel_keeps": duel_keeps_table,
    "noise": noise_table,
    "random_dice": random_dice_table,
    "td": td_table,
    "reproduce": reproduce_table,
}


def write_report(out: Path, readme: Path | None = None) -> bool:
    """Write summary.md. With a README, replace the text between its results markers.

    A table whose CSV files are missing is left out, and its place in the README stays as it is.
    False, and nothing is written, if there is no table at all.
    """
    out = Path(out)
    tables = {}
    for name, make in SECTIONS.items():
        try:
            tables[name] = make(out)
        except FileNotFoundError as error:  # that experiment has not been run
            print(f"{name}: skipped, {Path(error.filename).name} is missing")
    if not tables:
        return False
    text = "# Result tables\n\nGenerated from the CSV files by `smartdice report`.\n\n"
    text += DEFINITIONS + "\n"
    text += "".join(f"\n## {name}\n\n{table}\n" for name, table in tables.items())
    (out / "summary.md").write_text(text, encoding="utf-8", newline="\n")
    if readme:
        body = readme.read_text(encoding="utf-8")
        for name, table in tables.items():
            pattern = rf"(<!-- results:{name} -->\n).*?(<!-- /results -->)"
            body = re.sub(pattern, lambda m, t=table: f"{m[1]}{t}\n{m[2]}", body, flags=re.DOTALL)
        readme.write_text(body, encoding="utf-8", newline="\n")
    print("summary.md written")
    return True
