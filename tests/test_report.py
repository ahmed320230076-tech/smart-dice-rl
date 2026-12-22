"""Tables and figures: they regenerate from the committed CSVs and show the right rows."""

import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from smartdice import plots, report
from smartdice.cli import main

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "results"


def cells(table: str) -> list[list[str]]:
    lines = [x for x in table.splitlines() if x.startswith("|") and not x.startswith("|---")]
    return [[c.strip() for c in line.strip("|").split("|")] for line in lines]


def test_report_reproduces_the_committed_tables(tmp_path):
    shutil.copytree(RESULTS, tmp_path / "results")
    shutil.copy(ROOT / "README.md", tmp_path / "README.md")
    readme = tmp_path / "README.md"
    main(["report", "--out", str(tmp_path / "results"), "--readme", str(readme)])
    for name in ("results/summary.md", "README.md"):
        assert (tmp_path / name).read_bytes() == (ROOT / name).read_bytes(), name


def test_readme_markers_name_existing_tables():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    names = re.findall(r"<!-- results:(\w+) -->", text)
    assert "learners" in names and set(names) <= set(report.SECTIONS)
    assert text.count("<!-- /results -->") == len(names)


def test_a_bar_just_below_100_is_not_labelled_100():
    labels = [plots._whole(x) for x in (99.63, 99.99, 100.0, 97.2, 0.0)]
    assert labels == ["99.6", "100", "100", "97", "0"]


def test_report_fills_between_the_markers_only(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(
        "# T\nkeep\n<!-- results:td -->\nold\n<!-- /results -->\nafter\n", encoding="utf-8"
    )
    shutil.copytree(RESULTS, tmp_path / "results")
    report.write_report(tmp_path / "results", readme)
    body = readme.read_text(encoding="utf-8")
    assert body.startswith("# T\nkeep\n<!-- results:td -->\n| Board |")
    assert body.endswith("<!-- /results -->\nafter\n") and "old" not in body


def test_summary_states_the_definitions():
    text = (RESULTS / "summary.md").read_text(encoding="utf-8")
    for phrase in ("V*(1) - V_policy(1)", "below 1e-6", "at most 1 %", "n // 2 moves"):
        assert phrase in text


def duel_rows(board=30):
    rows = []
    for seed, shift in ((0, 0.0), (1, 0.02)):
        for seat, win, nobody, loss in (("first", 0.5, 0.1, 0.4), ("second", 0.2, 0.3, 0.5)):
            rows.append(
                {"board": board, "player": "P", "seed": seed, "opponent": "perfect", "seat": seat}
                | {"win": win + shift, "nobody": nobody, "loss": loss - shift}
            )
    return pd.DataFrame(rows)


def test_duel_table_keeps_the_seats_apart_and_averages_seeds(tmp_path):
    duel_rows().to_csv(tmp_path / "duel.csv", index=False)
    header, row = cells(report.duel_table(tmp_path))
    assert header[3].startswith("Moving first") and header[4].startswith("Moving second")
    assert row == ["30", "P", "perfect", "51.0 % / 10.0 % / 39.0 %", "21.0 % / 30.0 % / 49.0 %"]


def test_main_table_counts_seeds_and_never(tmp_path):
    base = {"board": 30, "budget": 100, "value_share": 1, "reward": 1, "moves": 4.0}
    rows = [
        base
        | {"learner": "DQN", "seed": s, "gap": gap, "solved": int(gap == 0), "near": near}
        | {"wins": wins, "wins_other_starts": 1.0, "moves_until_near": until}
        for s, gap, near, wins, until in (
            (0, 0.0, 1, 1, 80),
            (1, 4.0, 0, 0, np.nan),
            (2, 0.0, 1, 1, 40),
        )
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "main.csv", index=False)
    row = cells(report.main_table(tmp_path))[1]
    assert row[:6] == ["30", "DQN", "100", "2/3", "2/3", "1.33"]
    assert row[6] == "66.7 %" and row[-1] == "80 (1 never)"


def test_learners_table_is_one_row_per_player(tmp_path):
    rows = []
    for k, learner in enumerate(report.LEARNERS):
        for board in (30, 50, 100):
            for seed in range(1 if learner == "Furthest" else 2):
                bad = seed == 1 and board >= 50 or learner == "Furthest" and board == 100
                until = np.nan if bad and learner == "A2C" else 1000.0 * (k + 1) + 2000 * seed
                rows.append(
                    {"board": board, "learner": learner, "seed": seed, "solved": int(not bad)}
                    | {"gap": 3.0 * bad + (board == 100), "wins": int(not (bad and board == 50))}
                    | {"moves_until_near": np.nan if learner == "Furthest" else until}
                )
    rows.append(rows[0] | {"learner": "Random", "solved": 0})
    pd.DataFrame(rows).to_csv(tmp_path / "main.csv", index=False)
    header, *body = cells(report.learners_table(tmp_path))
    assert header[1:4] == ["Perfect on 30 squares", "on 50", "on 100"]
    assert [row[0] for row in body] == list(report.LEARNERS.values())
    assert body[0][1:] == ["2/2", "1/2", "1/2", "2.50", "2,000", "83.3 %"]
    assert body[4][5] == "never"  # A2C: the median of one value and never
    assert body[-1] == ["Rule: go as far as you can", "yes", "yes", "no", "4.00", "-", "100.0 %"]


def test_learning_tables_show_halves_of_a_percent():
    """173 of 200 boards is 86.5 %, which rounds to 86 without the decimal."""
    for table in (report.learning_rate_table, report.learning_size_table):
        assert "86.5 %" in table(RESULTS)


def test_unseen_table_shows_the_paired_difference_with_its_interval(tmp_path):
    for name in ("unseen.csv", "unseen_pools.csv"):
        shutil.copy(RESULTS / name, tmp_path)
    paired = {"agent": ["DQN, view 12"], "difference": [-0.04], "low": [-1.26], "high": [2.04]}
    pd.DataFrame(paired).to_csv(tmp_path / "unseen_paired.csv", index=False)
    table = report.unseen_table(tmp_path)
    header, *body = cells(table)
    assert header[-1] == "Difference to furthest, points [95 % interval]"
    shown = {row[0]: row[-1] for row in body}
    assert shown["DQN, view 12"] == "0.0 [-1.3, +2.0]" and shown["Random"] == "-"
    assert "not the luck of training" in table


def test_loops_table_shows_counts_per_bonus_and_gamma(tmp_path):
    rows = [
        {
            "reward": r,
            "bonus": b,
            "gamma": g,
            "boards": 50,
            "never_finish": n,
            "share": n / 50,
            "closest_call": 0.5,
            "ties": 0,
        }
        for r, b, g, n in (
            ("ladder bonus", 20, 0.9, 1),
            ("ladder bonus", 20, 0.95, 2),
            ("step cost", -1, 0.9, 0),
            ("step cost", -1, 0.95, 0),
        )
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "loops.csv", index=False)
    table = cells(report.loops_table(tmp_path))
    assert table[0] == ["Points per ladder", "gamma 0.9", "gamma 0.95"]
    assert table[1] == ["20", "1 (2.0 %)", "2 (4.0 %)"]
    assert table[2] == ["step cost", "0 (0.0 %)", "0 (0.0 %)"]


def test_figures_are_drawn_from_the_right_rows(tmp_path, monkeypatch):
    figures = []
    monkeypatch.setattr(plots, "_save", lambda fig, path: figures.append(fig))
    rows = duel_rows(50)
    other = duel_rows(30).assign(win=0.9, nobody=0.05, loss=0.05)
    frames = [rows.assign(opponent="rule"), rows, other.assign(opponent="rule"), other]
    pd.concat(frames).to_csv(tmp_path / "duel.csv", index=False)
    with plots.plt.rc_context(plots.STYLE):
        plots.duel(tmp_path, tmp_path)
        plots.unseen(RESULTS, tmp_path)
        plots.learning_rate(RESULTS, tmp_path)
        plots.loops(RESULTS, tmp_path)

    # duel.png is the 50-square board alone, duel_all.png has one row per board
    assert [len(f.axes) for f in figures[:2]] == [2, 4]
    for ax in figures[0].axes:
        assert ax.get_title(loc="left").startswith("50 squares")
    widths = [p.get_width() for p in figures[0].axes[1].patches]
    assert widths == pytest.approx([36.0, 20.0, 44.0])  # mean of both seats and both seeds
    widths = [p.get_width() for p in figures[1].axes[3].patches]
    assert widths == pytest.approx([90.0, 5.0, 5.0])

    unseen = pd.read_csv(RESULTS / "unseen.csv")
    ax = figures[2].axes[0]
    labels = [t.get_text() for t in ax.get_yticklabels()]
    dots = dict(zip(labels, [line.get_xdata() for line in ax.lines[: len(labels)]]))
    for agent in ("PPO, view 12", "Perfect player"):
        want = 100 * unseen[unseen.agent == agent].share
        assert np.allclose(np.sort(dots[agent]), np.sort(want))
    assert f"{unseen.boards.max()} unseen boards" in figures[2].get_suptitle()
    assert figures[2].axes[1].get_xlim() == plots.ZOOM

    rates = pd.read_csv(RESULTS / "learning_rate.csv")
    rates = rates[(rates.squares == 100) & (rates.train_moves == 30_000)]
    lines = figures[3].axes[-1].lines
    for line, algo in zip(lines, ("Q-learning", "SARSA")):
        want = rates[rates.algorithm == algo].sort_values("rate").solved_share
        assert np.allclose(line.get_ydata(), 100 * want)

    loops = pd.read_csv(RESULTS / "loops.csv")
    first = loops[(loops.reward == "ladder bonus") & np.isclose(loops.gamma, 0.9)]
    assert np.allclose(figures[4].axes[1].lines[0].get_ydata(), 100 * first.share)


def test_figures_render_from_the_committed_results(tmp_path):
    shutil.copytree(RESULTS, tmp_path / "results", ignore=shutil.ignore_patterns("figures"))
    main(["figures", "--out", str(tmp_path / "results")])
    drawn = sorted(p.name for p in (tmp_path / "results" / "figures").iterdir())
    assert drawn == sorted([f"{f.__name__}.png" for f in plots.FIGURES] + ["duel_all.png"])
