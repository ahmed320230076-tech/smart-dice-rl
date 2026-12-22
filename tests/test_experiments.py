"""The wiring of the experiments: settings reach the trainers, rows mean what they say."""

import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from smartdice import deep, exact, rules
from smartdice.board import (
    BOARDS,
    STEP_COST,
    TRAP,
    Board,
    Rewards,
    play,
    random_board,
    reward_designs,
    tables,
)
from smartdice.duel import Duel, Match
from smartdice.experiments import (
    Config,
    common,
    duel,
    learners,
    learning_rate,
    loops,
    noise,
    notebook,
    quick_config,
    random_dice,
    rewards,
    unseen,
)
from smartdice.tabular import greedy_policy

RESULTS = Path(__file__).parents[1] / "results"
EXACT_ROWS = ["Random", "Furthest", "Perfect player", "Fewest moves"]


def fake_run(policy, checkpoints=()):
    return SimpleNamespace(
        q=None,
        policy=policy,
        checkpoints=[(m, policy) for m in checkpoints],
        moves=None,
        evals=[],
    )


@pytest.fixture
def recorded(monkeypatch):
    """Replace the tabular trainer by one that only notes what it was asked to do."""
    calls = []

    def train(game, algo="q", **options):
        calls.append({"game": game, "algo": algo, **options})
        states = game.n_states
        run = fake_run(np.zeros(states, int), options.get("checkpoints", ()))
        run.moves = options.get("moves")
        run.q = np.zeros((states, game.n_actions))
        return run

    users = (common, learners, learning_rate, loops, noise, notebook, random_dice, rewards, unseen)
    for module in users:
        monkeypatch.setattr(module, "train", train)
    return calls


def test_held_out_seeds_are_used_nowhere_else():
    full = Config()
    ranges = {
        name: range(first, first + max(full.held_out, full.dice_boards, full.loop_boards))
        for name, first in common.HELD_OUT.items()
    }
    other = set(common.TRAIN_POOLS) | set(common.TEST_POOLS)
    other |= set(range(max(full.seeds, full.pairs, full.reward_seeds, full.held_out, 1000)))
    other |= set(range(1000, 1030)) | set(range(7000, 7100)) | set(range(50_000, 51_000))
    seen = set(other)
    for name, seeds in ranges.items():
        assert not seen & set(seeds), name
        seen |= set(seeds)
    assert common.TRAIN_POOLS == (0, 1, 2, 3, 4) and common.TEST_POOLS == (5, 6)
    # the committed boards were drawn from exactly these
    assert common.HELD_OUT == {
        "learning 100": 200_000,
        "learning 50": 210_000,
        "learning 200": 220_000,
        "learning dice": 230_000,
        "loops": 300_000,
    }


def test_held_out_boards_are_whole_random_boards_from_their_own_seeds():
    for squares, (snakes, ladders) in learning_rate.SIZES.items():
        first = common.HELD_OUT[f"learning {squares}"]
        expected = random_board(squares, snakes, ladders, random.Random(first + 3))
        assert learning_rate.held_out_board(squares, 3) == expected
    loop = random_board(100, 8, 8, random.Random(common.HELD_OUT["loops"] + 3))
    assert loops.loop_board(3) == loop


def test_learning_rate_passes_rate_algorithm_board_and_budget(recorded):
    cfg = Config(held_out=2, held_out_checkpoints=(100, 300))
    rows = learning_rate._rate_boards(cfg)
    assert len(recorded) == 2 * (8 + 2 + 2)
    on_100 = [c for c in recorded if c["game"].board.n == 100]
    assert {(c["algo"], c["alpha"]) for c in on_100} == {
        (algo, rate) for algo in ("q", "sarsa") for rate in (0.1, 0.2, 0.5, 1.0)
    }
    for n in (50, 200):
        used = {(c["algo"], c["alpha"]) for c in recorded if c["game"].board.n == n}
        assert used == {("q", 0.2), ("q", 1.0)}
    assert all(c["moves"] == 300 and c["checkpoints"] == (100, 300) for c in recorded)
    for call in recorded:
        n = call["game"].board.n
        assert call["game"].board == learning_rate.held_out_board(n, call["seed"])
    # each row says which run it came from
    want = [
        ({"q": "Q-learning", "sarsa": "SARSA"}[c["algo"]], c["alpha"], m)
        for c in recorded
        for m in (100, 300)
    ]
    assert list(zip(rows.algorithm, rows.rate, rows.train_moves)) == want


@pytest.mark.parametrize("board, wins", [(TRAP, 0), (BOARDS[30], 1)])
def test_learning_rows_say_whether_the_perfect_player_wins(recorded, monkeypatch, board, wins):
    monkeypatch.setattr(learning_rate, "held_out_board", lambda squares, i: board)
    rows = learning_rate._rate_boards(Config(held_out=1, held_out_checkpoints=(100,)))
    assert set(rows.perfect_wins) == {wins}


def test_rate_summary_counts_boards():
    rows = pd.DataFrame(
        {
            "squares": 100,
            "algorithm": "Q-learning",
            "rate": [0.2, 0.2, 0.2, 1.0],
            "train_moves": 10,
            "board_seed": [1, 2, 3, 1],
            "solved": [1, 0, 0, 1],
            "near": [1, 1, 0, 1],
            "wins": [1, 1, 1, 1],
            "perfect_wins": [1, 1, 0, 1],
            "gap": [0.0, 1.0, 5.0, 0.0],
        }
    )
    low, high = learning_rate.summarise_rates(rows).itertuples()
    assert (low.rate, low.boards, low.solved_share, low.mean_gap) == (0.2, 3, 1 / 3, 2.0)
    assert (low.near_share, low.median_gap, high.boards, high.solved_share) == (2 / 3, 1.0, 1, 1.0)
    assert (low.win_share, low.perfect_win_share) == (1, 2 / 3)


def test_random_dice_rate_study_trains_with_each_rate_and_reports_shares(recorded):
    cfg = Config(dice_boards=2, dice_checkpoints=(5, 9), rates=(0.1, 1.0))
    rows = learning_rate._rate_dice(cfg)
    assert [c["alpha"] for c in recorded] == [0.1, 1.0, 0.1, 1.0]
    assert [c["seed"] for c in recorded] == [0, 0, 1, 1]
    assert all(c["game"].actions == ("move", "pass") and c["moves"] == 9 for c in recorded)
    first = common.HELD_OUT["learning dice"]
    assert list(rows.board_seed.unique()) == [first, first + 1]
    board = recorded[0]["game"].board
    assert board == random_board(50, 5, 5, random.Random(first))
    # the all-"move" policy of the fake is the random-dice game without decisions
    assert rows.value[0] == pytest.approx(exact.solve_dice(board).values[1, 0])
    assert rows.optimum[0] == pytest.approx(exact.solve_dice(board, ("move", "pass")).values[1, 0])
    assert np.allclose(rows.share, rows.value / rows.optimum)


def test_board_change_gives_both_trainings_the_same_rate(recorded, monkeypatch):
    for rate in (0.2, 1.0):
        recorded.clear()
        curves = common.adaptation(0, rate, 7, 5)
        assert set(curves) == {"old", "empty"}
        first, old, empty = recorded
        assert [c["alpha"] for c in recorded] == [rate] * 3
        assert first["episodes"] == 7 and old["episodes"] == empty["episodes"] == 5
        assert old["q"] is not None and empty["q"] is None
        rng = random.Random(0)  # the notebook draws both boards from the pair's seed
        boards = [exact.safe_board(50, 5, 5, rng) for _ in range(2)]
        assert [first["game"].board, old["game"].board] == boards
        assert empty["game"].board == old["game"].board
        assert all((c["eps_start"], c["eps_end"]) == (0.2, 0.2) for c in recorded)


def test_main_gives_every_learner_the_same_moves(recorded, monkeypatch):
    deep_calls = []

    def train_drl(name, make_env, moves, *, seed=0, checkpoints=(), observations=None):
        deep_calls.append((name, make_env().game.board.n, moves, seed))
        policy = np.zeros(len(observations), int)
        return SimpleNamespace(
            checkpoints=[(m, policy) for m in checkpoints],
            moves=moves,
            seconds=1.0,
            parameters=7,
        )

    monkeypatch.setattr(deep, "train_drl", train_drl)
    cfg = Config(budgets={30: 800, 50: 1600}, seeds=3, deep_seeds=2, checkpoints=4)
    out = learners.main(cfg)
    assert learners.TABULAR == {
        "Q-learning 0.2": ("q", 0.2),
        "Q-learning 1.0": ("q", 1.0),
        "SARSA 0.2": ("sarsa", 0.2),
    }
    for call in recorded:
        assert call["checkpoints"] == common.log_points(call["moves"], cfg.checkpoints)
    runs = out["main.csv"]
    learnt = runs[~runs.learner.isin(EXACT_ROWS)]
    for board, budget in cfg.budgets.items():
        g = learnt[learnt.board == board]
        assert set(g.moves_played) == {budget} and set(g.budget) == {budget}
        counts = g.learner.value_counts().to_dict()
        assert counts == dict.fromkeys(learners.TABULAR, 3) | dict.fromkeys(common.DEEP, 2)
        calls = [c for c in recorded if c["game"].board == BOARDS[board]]
        assert [(c["algo"], c["alpha"], c["seed"]) for c in calls] == [
            (algo, rate, seed) for algo, rate in learners.TABULAR.values() for seed in range(3)
        ]
        assert all(c["moves"] == budget and c["checkpoints"][-1] == budget for c in calls)
        assert [c[0] for c in deep_calls if c[1] == board] == ["DQN"] * 2 + ["A2C"] * 2 + [
            "PPO"
        ] * 2
    assert {c[2] for c in deep_calls if c[1] == 50} == {1600}
    assert "seconds" not in runs.columns and "seconds" not in out["main_curves.csv"].columns
    assert len(out["main_seconds.csv"]) == len(learnt)
    exact_rows = runs[runs.learner.isin(EXACT_ROWS) & (runs.board == 30)]
    assert list(exact_rows.learner) == EXACT_ROWS


def test_exact_rows_of_main():
    board = BOARDS[50]
    best = common.best_value(board)
    rows = {r["learner"]: r for r in learners._exact_rows(board, best)}
    uniform = np.full((49, 6), 1 / 6)
    assert rows["Random"]["wins"] == exact.win_chance(board, uniform).chance
    assert rows["Random"]["gap"] == pytest.approx(best - exact.stochastic_value(board, uniform))
    assert rows["Perfect player"]["gap"] == pytest.approx(0, abs=1e-6)
    assert rows["Fewest moves"]["moves"] == exact.shortest_moves(board)[1]
    furthest = exact.policy_value(board, rules.furthest(board)).value
    assert rows["Furthest"]["gap"] == pytest.approx(best - furthest)


def test_grade_and_the_definitions():
    board = BOARDS[50]
    best = common.best_value(board)
    good = common.grade(board, exact.value_iteration(board).argmax(1), best)
    assert (good["solved"], good["near"], good["wins"]) == (1, 1, 1)
    stuck = common.grade(TRAP, exact.value_iteration(TRAP).argmax(1), 0.0 + 500)
    assert stuck["wins"] == 0 and np.isnan(stuck["moves"])
    # near is 1 % of the optimum, solved is 1e-6
    route = exact.value_iteration(board).argmax(1)
    value = exact.policy_value(board, route).value
    assert common.grade(board, route, value * 1.009)["near"] == 1
    assert common.grade(board, route, value * 1.02)["near"] == 0
    assert common.grade(board, route, value + 1e-5)["solved"] == 0


def test_wins_means_within_the_move_limit():
    board = Board("line", 30, ladders={}, snakes={})
    ones = np.zeros(30, int)  # always die 1: 29 moves, the limit is 15
    graded = common.grade(board, ones, common.best_value(board))
    assert (graded["moves"], graded["wins"]) == (29, 0)


def test_settled_needs_every_later_point():
    assert common.settled([(1, True), (2, False), (3, True), (4, True)]) == 3
    assert np.isnan(common.settled([(1, True), (2, False)]))
    assert common.settled([(1, True), (2, True)]) == 1


def test_log_points_end_at_the_budget_in_multiples_of_eight():
    for budget in (640, 15_000, 40_000):
        points = common.log_points(budget, 40)
        assert points[-1] == budget and points == sorted(set(points))
        assert all(p % 8 == 0 for p in points) and len(points) >= 6


def test_walk_and_limited_value_match_the_core():
    rng = np.random.default_rng(0)
    for i in range(5):
        board = loops.loop_board(i)
        t = tables(board)
        for policy in (rng.integers(6, size=100), exact.value_iteration(board).argmax(1)):
            value, circling = common.walk(t, policy)
            expected = exact.policy_value(board, policy)
            assert value == pytest.approx(expected.value) and circling == (expected.moves is None)
            probs = np.eye(6)[policy[:99]]
            game = play(board, policy)
            assert unseen.limited_value(board, probs) == pytest.approx(game.disc)


def test_optimal_policy_with_a_bonus():
    for board in (TRAP, BOARDS[50]):
        for scheme in (Rewards(), STEP_COST):
            got = rewards.optimal_policy(board, scheme)
            assert (got == exact.value_iteration(board, scheme).argmax(1)).all()
    naive = reward_designs(TRAP)["Naive progress"]
    assert exact.policy_value(TRAP, rewards.optimal_policy(TRAP, *naive)).moves is None


def test_switch_margin_is_the_value_of_the_nearest_policy_with_the_other_outcome():
    for board in (TRAP, BOARDS[30]):
        policy = exact.value_iteration(board).argmax(1)
        value, circling = common.walk(tables(board), policy)
        margin = loops.switch_margin(tables(board), policy, value, circling, 0.95)
        losses = []
        for square in range(board.n - 1):
            for action in range(6):
                other = policy.copy()
                other[square] = action
                got = exact.policy_value(board, other)
                if (got.moves is None) != circling:
                    losses.append(value - got.value)
        assert margin == pytest.approx(min(losses)) and margin > 0


def test_loop_shares_count_boards_not_runs(monkeypatch):
    boards = [BOARDS[30], TRAP, BOARDS[50]]
    monkeypatch.setattr(loops, "loop_board", lambda i: boards[i])
    cfg = Config(loop_boards=3, loop_seeds=3, loop_moves=300, bonuses=(0, 20), gammas=(0.95,))
    out = loops.loops(cfg)
    table = out["loops.csv"].set_index(["reward", "bonus"])
    assert (table.boards == 3).all()
    assert table.never_finish["ladder bonus", 20] == 1
    assert table.share["ladder bonus", 20] == pytest.approx(1 / 3)
    assert table.never_finish["ladder bonus", 0] == table.never_finish["step cost", -1] == 0
    agents = out["loops_agents.csv"]
    assert len(agents) == 2 * 3 and set(agents.board_seed) == {common.HELD_OUT["loops"] + 1}
    assert set(agents.reward) == {"course rewards", "step cost"}
    assert (agents[agents.reward == "step cost"].finishes == 1).all()
    clock = out["loops_clock.csv"]
    assert len(clock) == 1 and clock.wins[0] == 1 and clock.extra_moves[0] >= 0
    circles = out["loops_circles.csv"]
    assert list(circles.board) == ["Trap", f"random board {common.HELD_OUT['loops'] + 1}"]
    trap = circles.iloc[0]
    assert trap.circle == "9 16 2" and trap.lap_reward == 20
    assert trap.value == pytest.approx(
        exact.policy_value(TRAP, exact.value_iteration(TRAP).argmax(1)).value
    )
    assert trap.no_snake_value < trap.value and trap.no_snake_moves > 0


def test_a_looping_claim_needs_the_second_method(monkeypatch):
    monkeypatch.setattr(loops, "loop_board", lambda i: TRAP)
    monkeypatch.setattr(loops, "never_finishes", lambda *args: False)
    cfg = Config(loop_boards=1, bonuses=(20,), gammas=(0.95,))
    with pytest.raises(AssertionError, match="roll-out"):
        loops.loops(cfg)


def test_rewards_train_in_moves_with_each_design_and_rate(recorded):
    cfg = Config(reward_seeds=2, reward_budgets={"Board 100": 640, "Trap": 320}, checkpoints=3)
    out = rewards.rewards(cfg)
    assert len(recorded) == 2 * 5 * 2 * 2
    assert {(c["game"].board.n, c["moves"]) for c in recorded} == {(100, 640), (30, 320)}
    assert {c["alpha"] for c in recorded} == {0.2, 1.0}
    assert all("episodes" not in c for c in recorded)
    for call in recorded:  # twice as many looks as in main
        assert call["checkpoints"] == common.log_points(call["moves"], 2 * cfg.checkpoints)
    shaped = [c["game"]._bonus is not None for c in recorded]
    assert shaped == ([False] * 12 + [True] * 8) * 2  # the last two designs add a bonus
    assert [c["seed"] for c in recorded[:4]] == [0, 1, 0, 1]
    runs = out["rewards_runs.csv"]
    assert list(runs.design[:4]) == ["Initial"] * 4 and list(runs.rate[:4]) == [0.2, 0.2, 1.0, 1.0]
    exact_rows = out["rewards_exact.csv"].set_index(["board", "design"])
    assert exact_rows.finishes["Trap", "Initial"] == 0
    assert exact_rows.finishes["Trap", "Step cost"] == 1


def test_reward_summary_counts_never_as_late():
    runs = pd.DataFrame(
        {
            "board": "Trap",
            "design": "Sparse",
            "rate": 0.2,
            "seed": range(3),
            "wins": [1, 1, 0],
            "moves": [4.0, 6.0, np.nan],
            "shortest": [1, 0, 0],
            "moves_until_shortest": [100.0, np.nan, np.nan],
            "moves_until_within_3": [50.0, 70.0, np.nan],
        }
    )
    row = rewards.summarise_rewards(runs).iloc[0]
    assert np.isnan(row.median_until) and row.mean_moves == 5 and row.settled_share == 1 / 3
    assert row.median_until_within_3 == 70
    runs.moves_until_shortest = [100.0, 300.0, np.nan]
    assert rewards.summarise_rewards(runs).iloc[0].median_until == 300


def test_pools_are_safe_board_draws():
    for seed in (0, 1, 2):
        boards, _ = common.make_pool(seed, 100)
        rng = random.Random(seed)
        assert boards == [exact.safe_board(50, 5, 5, rng) for _ in range(100)]


def test_pools_count_the_boards_they_drop(monkeypatch):
    calls = []

    def every_other_game_fails(board, policy):
        calls.append(board)
        return SimpleNamespace(success=len(calls) % 2 == 0)

    monkeypatch.setattr(common, "play", every_other_game_fails)
    boards, dropped = common.make_pool(0, 4)
    assert (len(boards), dropped) == (4, 4) and boards == calls[1::2]


def test_unseen_passes_views_and_moves_and_uses_unseen_test_boards(recorded, monkeypatch):
    deep_calls = []

    def train_drl(name, make_env, moves, *, seed=0, **options):
        env = make_env()
        deep_calls.append((name, env.view, moves, seed, env.game.boards))
        return SimpleNamespace(model=env.view, seconds=1.0)

    seen = []

    def greedy_actions(model, observations):
        seen.append((model, observations.shape))
        return np.zeros(len(observations), int)

    monkeypatch.setattr(deep, "train_drl", train_drl)
    monkeypatch.setattr(deep, "greedy_actions", greedy_actions)
    cfg = Config(pool=2, unseen_moves=640, unseen_seeds=2)
    out = unseen.unseen(cfg)
    train = [b for s in range(5) for b in common.make_pool(s, 2)[0]]
    test = [b for s in (5, 6) for b in common.make_pool(s, 2)[0]]
    assert [(c[0], c[1], c[3]) for c in deep_calls] == [
        (name, view, seed)
        for name, view in (("DQN", 12), ("A2C", 12), ("PPO", 12), ("PPO", 6), ("PPO", 24))
        for seed in (0, 1)
    ]
    assert all(c[2] == 640 and c[4] == train for c in deep_calls)
    assert all(shape == (50, 1 + 3 * view) for view, shape in seen)
    assert all(c["moves"] == 640 for c in recorded) and len(recorded) == 4
    boards = out["unseen_boards.csv"]
    assert (boards.groupby(["agent", "seed"]).board.count() == len(test)).all()
    perfect = boards[boards.agent == "Perfect player"]
    assert np.allclose(perfect.gap, 0, atol=1e-6) and np.allclose(perfect.disc, perfect.disc_best)
    assert list(perfect.disc_best) == [
        play(b, exact.value_iteration(b).argmax(1)).disc for b in test
    ]
    assert set(out["unseen.csv"].agent) >= {"Random", "Furthest", "Planner, view 6"}
    pd.testing.assert_frame_equal(out["unseen_paired.csv"], unseen.paired_to_furthest(boards))


def test_unseen_summary_is_a_ratio_of_means_compared_with_furthest():
    rows = []
    for agent, discs in (("Furthest", [10.0, 50.0, 30.0]), ("PPO, view 12", [20.0, 50.0, 10.0])):
        for board, disc in enumerate(discs):
            rows.append(
                {"agent": agent, "view": 6, "seed": 0, "board": board, "wins": 1, "moves": 5}
                | {"disc": disc, "disc_best": [20.0, 100.0, 30.0][board], "gap": 1.0}
            )
    table = unseen.summarise_unseen(pd.DataFrame(rows)).set_index("agent")
    assert table.share["PPO, view 12"] == 80 / 150
    assert table.better_than_furthest["PPO, view 12"] == 1
    assert table.worse_than_furthest["PPO, view 12"] == 1
    assert table.better_than_furthest["Furthest"] == 0


def test_paired_difference_averages_seeds_and_resamples_boards():
    rows = []
    for agent, seed, discs in (
        ("Furthest", 0, [10.0, 50.0]),
        ("PPO, view 12", 0, [20.0, 50.0]),
        ("PPO, view 12", 1, [30.0, 40.0]),
        ("Random", 0, [0.0, 0.0]),
        ("Perfect player", 0, [20.0, 100.0]),
    ):
        for board, disc in enumerate(discs):
            row = {"agent": agent, "seed": seed, "board": board, "disc": disc}
            rows.append(row | {"disc_best": [20.0, 100.0][board]})
    table = unseen.paired_to_furthest(pd.DataFrame(rows))
    assert list(table.agent) == ["PPO, view 12"]
    # per board the seeds average 25 and 45, so 15 and -5 more than furthest
    assert table.difference[0] == pytest.approx(100 * 5 / 60)
    # two boards: a resample is board 0 twice, both, or board 1 twice
    assert (table.low[0], table.high[0]) == pytest.approx((100 * -10 / 200, 100 * 30 / 40))


def test_committed_paired_differences_follow_from_the_committed_boards():
    again = unseen.paired_to_furthest(pd.read_csv(RESULTS / "unseen_boards.csv"))
    saved = pd.read_csv(RESULTS / "unseen_paired.csv")
    pd.testing.assert_frame_equal(again, saved, rtol=1e-8)
    assert len(saved) == 10


def test_seats_are_the_right_way_round():
    class Fake:
        def match(self, first, second):
            return {("me", "them"): Match(0.7, 0.2, 0.1), ("them", "me"): Match(0.6, 0.3, 0.1)}[
                first, second
            ]

    got = duel.seats(Fake(), "me", "them")
    assert got["first"] == {"win": 0.7, "nobody": 0.1, "loss": 0.2}
    assert got["second"] == {"win": 0.3, "nobody": 0.1, "loss": 0.6}


def test_keeping_the_solved_result():
    race = Duel(BOARDS[30])
    perfect = duel.keep_shares(race, race.perfect_player())
    for name in ("all", "reachable"):
        assert perfect[f"keeps_{name}"] == pytest.approx(1)
        assert perfect[f"keeps_{name}_matter"] == pytest.approx(1)
    got = duel.keep_shares(race, race.random_player())
    assert 0 < got["keeps_all_matter"] < got["keeps_all"] < 1
    assert got["all_positions"] == 29 * 29 > got["reachable_positions"]
    assert 0 < got["reachable_matter_positions"] < got["reachable_positions"]


def test_reachable_positions_never_have_a_piece_on_a_jump_start():
    race = Duel(BOARDS[30])
    positions = [divmod(int(i), race.n) for i in duel.reachable(race)]
    assert (0, 0) in positions
    for me, other in positions:
        assert me + 1 not in race.board.jumps and other + 1 not in race.board.jumps


def test_duel_players_are_trained_as_stated(monkeypatch):
    calls = []

    def against(duel, **options):
        calls.append(("rule", options))
        return fake_run(np.zeros(duel.size, int))

    def itself(duel, **options):
        calls.append(("self", options))
        return fake_run(np.zeros(duel.size, int))

    monkeypatch.setattr(duel, "train_against", against)
    monkeypatch.setattr(duel, "self_play", itself)
    cfg = Config()
    players = duel.learned_players(Duel(BOARDS[30]), cfg, 4)
    assert list(players) == ["Q vs rule", "Self-play, rate 1.0", "Self-play, rate 0.1"]
    assert calls == [
        ("rule", {"episodes": 60_000, "seed": 4}),
        ("self", {"alpha": 1.0, "episodes": 60_000, "seed": 4}),
        ("self", {"alpha": 0.1, "episodes": 60_000, "seed": 4}),
    ]


def test_noise_study_keeps_exploring_and_starts_anywhere(recorded):
    out = noise.noise(Config(noise_games=11, noise_seeds=1))
    assert [(c["algo"], c["alpha"]) for c in recorded[:3]] == [
        ("q", 0.1),
        ("q", 1.0),
        ("sarsa", 0.1),
    ]
    for call in recorded:
        assert call["game"].random_start and call["episodes"] == 11
        assert call["eps_start"] == call["eps_end"] == 0.4
    runs = out["noise.csv"]
    board = BOARDS[30]
    policy = np.zeros(30, int)
    first = runs.iloc[0]
    assert first.clean == pytest.approx(exact.policy_value(board, policy).value)
    assert first.noisy == pytest.approx(
        exact.stochastic_value(board, exact.noisy_probs(policy, 0.4))
    )
    assert first.best_clean > first.best_noisy > first.noisy


def test_accepted_snakes_are_those_the_shield_is_kept_for():
    board = BOARDS[30]
    never = np.zeros(board.n * 12, int)
    assert random_dice.accepted_snakes(board, never) == "14 21 28"
    assert random_dice.accepted_snakes(board, np.ones(board.n * 12, int)) == ""


def test_random_dice_study_trains_on_each_board_and_fills_the_right_columns(recorded, monkeypatch):
    td_calls = []

    def td0(board, episodes, *, seed=0):
        td_calls.append((board, episodes, seed))
        return np.zeros(board.n)

    monkeypatch.setattr(random_dice, "td0", td0)
    cfg = Config(pass_episodes=7, shield_episodes=9, dice_seeds=2, td_episodes=11)
    out = random_dice.random_dice(cfg)
    variants = ((("move", "pass"), 7), (("move", "shield"), 9))
    want = [
        (BOARDS[n], actions, episodes, 0.05, seed)
        for n in (30, 50, 100)
        for actions, episodes in variants
        for seed in (0, 1)
    ]
    got = [
        (c["game"].board, c["game"].actions, c["episodes"], c["alpha"], c["seed"]) for c in recorded
    ]
    assert got == want
    assert td_calls == [(BOARDS[n], 11, seed) for n in (30, 50, 100) for seed in (0, 1)]
    row = out["random_dice.csv"].iloc[0]
    assert (row.board, row.variant, row.policy) == (30, "move only", "No decision")
    chance, moves = exact.dice_win_chance(BOARDS[30], np.zeros(30 * 12, int), ("move",), 0)
    assert (row.win, row.moves) == pytest.approx((chance, moves))
    assert row.value == pytest.approx(exact.solve_dice(BOARDS[30]).values[1, 0])
    assert out["td.csv"].exact_value.iloc[0] == pytest.approx(row.value)


def test_greedy_ties_are_the_first_die():
    assert (greedy_policy(np.zeros((3, 6))) == 0).all()


@pytest.mark.reproduction
def test_every_reproduction_row_matches():
    rows = notebook.reproduce(Config())["reproduce.csv"]
    assert len(rows) == 3 * 4 + 5 + 9 + 4 + 1 + 1 + 1
    assert list(rows.quantity[rows.match == 0]) == []


def test_quick_settings_are_small():
    quick, full = quick_config(), Config()
    assert quick != full and quick.unseen_moves < full.unseen_moves
    assert (
        full.seeds == 20
        and full.deep_seeds == 5
        and full.budgets == {30: 15_000, 50: 25_000, 100: 40_000}
    )
