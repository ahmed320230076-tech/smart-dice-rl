import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from smartdice import cli, experiments, report

ROOT = Path(__file__).parents[1]
QUICK_KEYS = "learning_rate,loops,rewards,duel,noise,random_dice"


def test_quick_run_writes_the_files_and_is_repeatable(tmp_path):
    first, second = tmp_path / "one", tmp_path / "two"
    for out in (first, second):
        cli.main(["run", "--quick", "--only", QUICK_KEYS, "--out", str(out)])
    names = sorted(p.name for p in first.glob("*.csv"))
    assert names == [
        "board_change.csv",
        "board_change_pairs.csv",
        "duel.csv",
        "duel_keeps.csv",
        "duel_solution.csv",
        "learning_rate.csv",
        "learning_rate_boards.csv",
        "learning_rate_dice.csv",
        "learning_rate_dice_boards.csv",
        "loops.csv",
        "loops_agents.csv",
        "loops_boards.csv",
        "loops_circles.csv",
        "loops_clock.csv",
        "noise.csv",
        "noise_differ.csv",
        "random_dice.csv",
        "rewards.csv",
        "rewards_exact.csv",
        "rewards_runs.csv",
        "td.csv",
    ]
    for name in names:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name
        assert b"\r\n" not in (first / name).read_bytes(), name
    env = json.loads((first / "environment.json").read_text(encoding="utf-8"))
    assert set(env) == {
        "python",
        "numpy",
        "pandas",
        "matplotlib",
        "gymnasium",
        "torch",
        "stable-baselines3",
        "os",
        "cpu",
        "torch_threads",
    }
    assert set(pd.read_csv(first / "duel.csv").opponent) == {"rule", "perfect"}


def test_quick_goes_to_its_own_folder_and_skips_reproduce(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    cli.main(["run", "--quick", "--only", "reproduce"])
    assert "reproduce: skipped" in capsys.readouterr().out
    assert (tmp_path / "results_quick").is_dir() and not (tmp_path / "results").exists()


def test_the_keys_and_their_order():
    assert list(experiments.EXPERIMENTS) == [
        "main",
        "learning_rate",
        "loops",
        "rewards",
        "unseen",
        "duel",
        "noise",
        "random_dice",
        "reproduce",
    ]


def test_unknown_key_and_missing_torch(tmp_path, capsys, monkeypatch):
    with pytest.raises(SystemExit) as stop:
        cli.main(["run", "--only", "nothing", "--out", str(tmp_path / "x")])
    assert stop.value.code == 2 and "unknown experiment" in capsys.readouterr().err
    monkeypatch.setattr(cli, "has_deep", lambda: False)
    with pytest.raises(SystemExit) as stop:
        cli.main(["run", "--only", "unseen", "--out", str(tmp_path / "x")])
    assert stop.value.code == 2 and "need torch" in capsys.readouterr().err
    assert not (tmp_path / "x").exists()


@pytest.mark.parametrize("command", ["report", "figures"])
def test_missing_results_give_a_clean_error(tmp_path, capsys, command):
    out = tmp_path / "nothing"
    with pytest.raises(SystemExit) as stop:
        cli.main([command, "--out", str(out)])
    assert stop.value.code == 2 and "no results" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("only", ["duel, rewards", "duel,rewards,"])
def test_only_takes_spaces_after_commas(tmp_path, monkeypatch, only):
    ran = []
    monkeypatch.setattr(cli, "run", lambda keys, cfg, out: ran.append(keys))
    cli.main(["run", "--only", only, "--out", str(tmp_path)])
    assert ran == [["duel", "rewards"]]


@pytest.mark.parametrize("only", ["", " , "])
def test_an_empty_only_list_is_an_error(tmp_path, capsys, monkeypatch, only):
    monkeypatch.setattr(cli, "run", lambda *_: pytest.fail("ran experiments"))
    with pytest.raises(SystemExit) as stop:
        cli.main(["run", "--only", only, "--out", str(tmp_path / "x")])
    assert stop.value.code == 2 and "names no experiment" in capsys.readouterr().err


def test_figures_skip_what_has_no_csv(tmp_path, capsys):
    for name in ("duel.csv", "loops_circles.csv"):
        shutil.copy(ROOT / "results" / name, tmp_path)
    cli.main(["figures", "--out", str(tmp_path)])
    drawn = sorted(p.name for p in (tmp_path / "figures").iterdir())
    assert drawn == ["duel.png", "duel_all.png"]
    assert capsys.readouterr().out.splitlines() == [
        "gap_curves: skipped, main_curves.csv is missing",
        "learning_rate: skipped, learning_rate.csv is missing",
        "loops: skipped, loops.csv is missing",
        "unseen: skipped, unseen.csv is missing",
        "figures written to figures/",
    ]


def test_report_skips_what_has_no_csv(tmp_path, capsys):
    shutil.copy(ROOT / "results" / "duel.csv", tmp_path)
    readme = tmp_path / "README.md"
    markers = "<!-- results:{} -->\nold\n<!-- /results -->\n"
    readme.write_text(markers.format("learners") + markers.format("duel"), encoding="utf-8")
    cli.main(["report", "--out", str(tmp_path), "--readme", str(readme)])
    body = readme.read_text(encoding="utf-8")
    assert body.startswith(markers.format("learners") + "<!-- results:duel -->\n| Board |")
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert [x for x in summary.splitlines() if x.startswith("## ")] == ["## duel"]
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == len(report.SECTIONS) and lines[-1] == "summary.md written"
    assert "learners: skipped, main.csv is missing" in lines
    assert "reproduce: skipped, reproduce.csv is missing" in lines


@pytest.mark.parametrize("command", ["report", "figures"])
def test_results_that_give_nothing_are_an_error(tmp_path, capsys, command):
    shutil.copy(ROOT / "results" / "unseen_seconds.csv", tmp_path)
    with pytest.raises(SystemExit) as stop:
        cli.main([command, "--out", str(tmp_path)])
    assert stop.value.code == 2 and "nothing to make" in capsys.readouterr().err
    assert [p.name for p in tmp_path.iterdir()] == ["unseen_seconds.csv"]


def test_a_missing_readme_is_an_error_and_nothing_is_written(tmp_path, capsys):
    shutil.copy(ROOT / "results" / "duel.csv", tmp_path)
    with pytest.raises(SystemExit) as stop:
        cli.main(["report", "--out", str(tmp_path), "--readme", str(tmp_path / "no.md")])
    assert stop.value.code == 2 and "file not found" in capsys.readouterr().err
    assert [p.name for p in tmp_path.iterdir()] == ["duel.csv"]
