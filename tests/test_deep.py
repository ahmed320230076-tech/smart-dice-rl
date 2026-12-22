"""The networks: budgets are met exactly, runs repeat, and the two deep keys run end to end."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from smartdice import cli, deep  # noqa: E402
from smartdice.board import BOARDS  # noqa: E402
from smartdice.envs import BoardViewEnv, SmartDiceEnv, view_observations  # noqa: E402

pytestmark = pytest.mark.deep

BOARD = BOARDS[30]


def train(name, moves, seed=0, checkpoints=()):
    return deep.train_drl(
        name,
        lambda: SmartDiceEnv(BOARD),
        moves,
        seed=seed,
        checkpoints=checkpoints,
        observations=np.arange(BOARD.n),
    )


@pytest.mark.parametrize("name, moves", [("DQN", 800), ("A2C", 400), ("PPO", 1200)])
def test_trains_exactly_the_budget_and_repeats(name, moves):
    one = train(name, moves, checkpoints=[104, moves])
    two = train(name, moves, checkpoints=[moves])
    other = train(name, moves, seed=1, checkpoints=[moves])
    assert one.moves == two.moves == moves
    assert [m for m, _ in one.checkpoints] == [104, moves]
    policy = one.checkpoints[-1][1]
    assert policy.shape == (30,) and set(policy) <= set(range(6))
    assert (policy == two.checkpoints[-1][1]).all()  # watching a run does not change it
    weights = [p.detach().numpy().copy() for p in one.model.policy.parameters()]
    again = [p.detach().numpy() for p in two.model.policy.parameters()]
    assert all((a == b).all() for a, b in zip(weights, again))
    assert not all(
        (a == b.detach().numpy()).all() for a, b in zip(weights, other.model.policy.parameters())
    )
    assert one.parameters == 30 * 64 + 64 + 64 * 64 + 64 + 64 * 6 + 6


def test_settings_reach_stable_baselines(monkeypatch):
    seen = {}

    def scale(self, reward):
        seen["scaled"] = reward * deep.REWARD_SCALE
        return seen["scaled"]

    monkeypatch.setattr(deep.ScaleReward, "reward", scale)
    model = train("PPO", 1040).model
    assert model.n_envs == 8 and model.learning_rate == 1e-3 and model.ent_coef == 0.05
    assert model.gamma == 0.95 and model.num_timesteps == 1040
    assert model.n_steps == 2  # the last, shorter batch: 16 moves after the full one of 1024
    assert model.policy.net_arch == [64, 64] and "scaled" in seen
    dqn = train("DQN", 600).model
    assert dqn.exploration_fraction == 0.5 and dqn.train_freq.frequency == 4


def test_a_budget_that_the_environments_cannot_share_is_refused():
    with pytest.raises(ValueError, match="multiple"):
        train("A2C", 401)


def test_board_view_network_gives_an_action_per_square():
    run = deep.train_drl("A2C", lambda: BoardViewEnv([BOARD], 6), 160, seed=0)
    actions = deep.greedy_actions(run.model, view_observations(BOARD, 6))
    assert actions.shape == (30,) and set(actions) <= set(range(6))


def test_main_and_unseen_run_and_repeat(tmp_path):
    for name in ("one", "two"):
        cli.main(["run", "--quick", "--only", "main,unseen", "--out", str(tmp_path / name)])
    names = sorted(p.name for p in (tmp_path / "one").glob("*.csv"))
    assert names == [
        "main.csv",
        "main_curves.csv",
        "main_seconds.csv",
        "unseen.csv",
        "unseen_boards.csv",
        "unseen_paired.csv",
        "unseen_pools.csv",
        "unseen_seconds.csv",
    ]
    for name in names:
        if name.endswith("seconds.csv"):
            continue
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes(), (
            name
        )
    main = pd.read_csv(tmp_path / "one" / "main.csv")
    nets = main[main.learner.isin(["DQN", "A2C", "PPO"])]
    assert len(nets) == 9 and (nets.moves_played == 640).all()


def test_dqn_parameter_count_matches_the_formula():
    model = SimpleNamespace(policy=train("DQN", 600).model.policy)
    assert deep._parameters(model, "DQN") == 30 * 64 + 64 + 65 * 64 + 65 * 6
