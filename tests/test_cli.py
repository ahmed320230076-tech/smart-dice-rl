import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from smartdice import cli, experiments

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


@pytest.mark.parametrize("command", ["report", "figures"])
def test_half_finished_results_give_a_clean_error(tmp_path, capsys, command):
    shutil.copy(ROOT / "results" / "duel.csv", tmp_path)
    with pytest.raises(SystemExit) as stop:
        cli.main([command, "--out", str(tmp_path)])
    assert stop.value.code == 2 and "file not found" in capsys.readouterr().err
