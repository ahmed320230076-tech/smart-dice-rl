"""Every number and countable statement in the README, checked against results/ and the code.

Each test quotes the README sentence, with the numbers recomputed here (not with report.py), so it
fails when the sentence changes and when the results no longer support it. Grouped by section.
"""

import ast
import inspect
import json
import random
import re
import tomllib
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from smartdice import exact, rules
from smartdice.board import BOARDS, DICE, GAMMA, TRAP, Rewards, random_board, transition
from smartdice.duel import Duel, train_against
from smartdice.experiments import EXPERIMENTS, Config, common, duel, learning_rate, loops
from smartdice.experiments.random_dice import DICE_VARIANTS
from smartdice.tabular import SoloGame, train

ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
TEXT = " ".join(README.replace("**", "").split())
WORDS = {3: "three", 5: "five", 6: "six"}
TABULAR = ("Q-learning 1.0", "Q-learning 0.2", "SARSA 0.2")
NETWORKS = ("DQN", "A2C", "PPO")


def says(*sentences: str) -> None:
    for sentence in sentences:
        assert sentence in TEXT, sentence


@cache
def table(name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "results" / f"{name}.csv")


def rows(name: str, **where) -> pd.DataFrame:
    frame = table(name)
    for column, value in where.items():
        frame = frame[frame[column] == value]
    assert len(frame), (name, where)
    return frame


def one(name: str, column: str, **where):
    values = rows(name, **where)[column]
    assert len(values) == 1, (name, where)
    return values.iloc[0]


def pct(share: float, digits: int = 0) -> str:
    return f"{100 * share:.{digits}f}%"


def source(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def learners(**where) -> pd.DataFrame:
    frame = rows("main", **where)
    return frame[frame.learner.isin(TABULAR + NETWORKS)]


# Introduction


def test_five_algorithms_and_all_agents_win():
    agents = learners()
    algorithms = {name.split()[0] for name in agents.learner}
    assert set(agents.board) == set(BOARDS) and (agents.wins == 1).all()
    says(
        f"{WORDS[len(algorithms)].title()} reinforcement learning (RL) algorithms learn the "
        f"{WORDS[len(BOARDS)]} boards from my course easily: all {len(agents)} trained agents win."
    )


def test_point_learning_rate():
    solved = {
        rate: rows(
            "learning_rate_boards",
            squares=100,
            algorithm="Q-learning",
            rate=rate,
            train_moves=30_000,
        ).solved
        for rate in (0.2, 1.0)
    }
    assert solved[1.0].all()
    says(
        "One number made Q-learning perfect. With the learning rate from my course notebook "
        f"(0.2), it found perfect play on {solved[0.2].sum()} of {len(solved[0.2])} random boards "
        f"of 100 squares. With 1.0 it found it on all {len(solved[1.0])}, and much sooner."
    )
    notebook = source("notebooks/original_course_notebook.ipynb")
    assert "episodes=1500, alpha=0.2" in notebook
    early = rows("learning_rate", squares=100, algorithm="Q-learning", train_moves=10_000)
    assert early.set_index("rate").solved_share[1.0] > solved[0.2].mean()


def test_point_rewards():
    circling = rows("loops_boards", reward="ladder bonus", bonus=20, gamma=GAMMA)
    says(
        f"The course gives {Rewards().ladder:.0f} points for every ladder. On "
        f"{circling.loops.sum()} of {len(circling):,} random boards the best strategy is then to "
        "go round in circles for ever."
    )


def test_point_race():
    agent = rows("duel", board=50, player="Q vs rule")
    mean = agent.groupby(["opponent", "seat"])[["win", "loss"]].mean()
    assert np.isclose(mean.loss["perfect", "first"], 1)
    says(
        f"An agent that won {pct(mean.win['rule', 'first'], 1)} of its games was weak.",
        "Against a perfect player it lost every game when it moved first, and "
        f"{pct(mean.loss['perfect', 'second'])} when it moved second.",
        f"### Winning {pct(mean.win['rule', 'first'], 1)} of the time was no sign of strength",
    )


def network_shares() -> pd.Series:
    unseen = rows("unseen", view=12)
    return unseen[unseen.agent.str.startswith(NETWORKS)].groupby("agent").share.mean()


def test_point_networks():
    shares = network_shares()
    furthest = one("unseen", "share", agent="Furthest")
    (runs,) = {rows("unseen", agent=f"{name}, view 12").seed.nunique() for name in NETWORKS}
    says(
        f"On {one('unseen', 'boards', agent='Furthest')} boards they had never seen, they earned "
        f"{100 * shares.min():.1f} to {pct(shares.max(), 1)} of the best possible points, "
        f"averaged over {WORDS[runs]} runs each. Always going as far as the die allows earned "
        f"{pct(furthest, 1)}."
    )
    assert shares.min() > furthest


def test_web_demo_and_page():
    circle = [int(s) for s in one("loops_circles", "circle", board="Trap").split()]
    says(
        "![Animation of the web page: the perfect player walks round squares "
        f"{circle[0]}, {circle[1]} and {circle[2]} for ever and never reaches the goal]"
        "(web/demo.gif)",
        "Download the project and open `web/index.html` in a browser. There is nothing to "
        "install, and it loads nothing from the internet. You can play alone, race the trained "
        "agents or the perfect player, or change the rewards and watch the perfect player start "
        "to circle.",
    )
    page = source("web/index.html")
    assert all(f'data-mode="{mode}"' in page for mode in ("solo", "race", "rewards"))
    for file in (ROOT / "web").glob("*"):
        if file.suffix in (".html", ".js", ".css"):
            code = file.read_text(encoding="utf-8")
            assert not re.search(r"""(src|href)=["']https?:|url\(["']?http|fetch\(""", code), file


# The game


def test_rules_and_reward_table():
    r = Rewards()
    says(
        f"You start on square 1 and pick a number from {min(DICE)} to {max(DICE)} for every move. "
        "Ladders take you up, snakes take you down.",
        "| Reach the goal | Climb a ladder | Slide down a snake | Any other move "
        "| Too far (you stay) |",
        f"| +{r.goal:.0f} | +{r.ladder:.0f} | {r.snake:.0f} | {r.normal:.0f} | {r.invalid:.0f} |",
    )
    board = BOARDS[30]
    assert transition(board, 1, 2) == (12, r.ladder, False, "ladder")
    assert transition(board, 13, 1) == (5, r.snake, False, "snake")
    assert transition(board, 29, 6) == (29, r.invalid, False, "invalid")
    assert transition(board, 29, 1) == (30, r.goal, True, "goal")


def test_discount_move_limit_and_gap():
    says(
        f"Points lose {pct(1 - GAMMA)} of their value with every move (a discount factor of "
        f"{GAMMA}), so sooner is better.",
        "A game is lost after half as many moves as the board has squares.",
        "An agent's gap is what it misses: the perfect player's points minus its own, computed "
        "exactly from square 1. A gap of 0 means perfect play from the start of the game.",
    )
    assert inspect.signature(exact.policy_value).parameters["start"].default == 1
    assert all(board.max_moves == n // 2 for n, board in BOARDS.items())
    assert np.allclose(rows("main", learner="Perfect player").gap, 0)


# Results: the learning rate


def learner_row(learner: str, name: str) -> str:
    cells = [name]
    for board in (30, 50, 100):
        solved = rows("main", board=board, learner=learner).solved
        rule = learner == "Furthest"
        cells.append(("yes" if solved.all() else "no") if rule else f"{solved.sum()}/{len(solved)}")
    large = rows("main", board=100, learner=learner)
    median = np.median(large.moves_until_near.fillna(np.inf))
    until = "-" if learner == "Furthest" else "never" if np.isinf(median) else f"{median:,.0f}"
    wins = rows("main", learner=learner).wins.mean()
    cells += [f"{abs(large.gap.mean()):.2f}", until, f"{100 * wins:.1f} %"]
    return "| " + " | ".join(cells) + " |"


def test_learner_table():
    header = (
        "| Player | Perfect on 30 squares | on 50 | on 100 | Average gap on 100 "
        "| Moves until near-perfect on 100 | Wins, all boards |"
    )
    expected = [header, "|---|---|---|---|---|---|---|"]
    expected += [
        learner_row(learner, name)
        for learner, name in [
            ("Q-learning 1.0", "Q-learning, rate 1.0"),
            ("Q-learning 0.2", "Q-learning, rate 0.2"),
            ("SARSA 0.2", "SARSA, rate 0.2"),
            ("DQN", "DQN"),
            ("A2C", "A2C"),
            ("PPO", "PPO"),
            ("Furthest", "Rule: go as far as you can"),
        ]
    ]
    block = README.split("<!-- results:learners -->\n")[1].split("\n<!-- /results -->")[0]
    assert block.splitlines() == expected


def test_figure_captions():
    curves = table("main_curves")
    says(
        "![Mean gap to the perfect player during training, for "
        f"{WORDS[curves.learner.nunique()]} learners on {WORDS[curves.board.nunique()]} boards]"
        "(results/figures/gap_curves.png)",
        "![Share of random boards solved exactly, by learning rate, for Q-learning and SARSA]"
        "(results/figures/learning_rate.png)",
        "![Left: the circle on the trap board. Right: share of boards never finished, by points "
        "per ladder](results/figures/loops.png)",
    )


def test_budgets_and_seeds():
    budgets = {}
    for board in BOARDS:
        played = learners(board=board).moves_played.unique()
        assert len(played) == 1
        budgets[board] = int(played[0])
    runs = learners().groupby(["board", "learner"]).seed.nunique()
    (tabular,) = {runs[b, name] for b in BOARDS for name in TABULAR}
    (deep,) = {runs[b, name] for b in BOARDS for name in NETWORKS}
    says(
        f"These are the {WORDS[len(BOARDS)]} boards from the course. On each one, every learner "
        f"played the same number of moves: {budgets[30]:,}, {budgets[50]:,} and "
        f"{budgets[100]:,}. Q-learning and SARSA keep a table of values and were trained {tabular} "
        f"times each; the {WORDS[len(NETWORKS)]} neural networks (DQN, A2C, PPO) {deep} times "
        "each.",
        '"Perfect" counts the runs that ended with a gap of 0. "Near-perfect" means losing at '
        "most 1% of the points, and staying there; that column shows the median run.",
    )
    assert common.NEAR == 0.01


def test_simple_rule_and_runs_that_copy_it():
    rule = rows("main", learner="Furthest").set_index("board")
    assert list(rule.solved[[30, 50, 100]]) == [1, 1, 0]
    same = {}
    for name in ("A2C", "SARSA 0.2"):
        runs = rows("main", board=100, learner=name)
        same[name] = (int(np.isclose(runs.gap, rule.gap[100]).sum()), len(runs))
    assert same["A2C"][0] == same["A2C"][1]
    says(
        "The simple rule in the last row is already perfect on the two smaller boards, so they "
        "are too easy to say much.",
        f"On 100 squares, all A2C runs and {same['SARSA 0.2'][0]} of {same['SARSA 0.2'][1]} SARSA "
        "runs score exactly what that rule scores.",
    )


def test_rate_of_one_replaces_the_estimate():
    run = train(SoloGame(BOARDS[30]), alpha=1.0, moves=1)
    (state, action), *others = np.argwhere(run.q != 0)
    assert not others and run.q[state, action] == transition(BOARDS[30], 1, action + 1)[1]
    says(
        "A learning rate of 1.0 means that new experience replaces the old estimate completely.",
        "the same die on the same square always does the same thing.",
        "To check that this was not luck, I tried it on "
        f"{one_board_count()} new random boards of 100 squares:",
    )


def one_board_count() -> int:
    counts = rows("learning_rate", squares=100).boards.unique()
    assert len(counts) == 1
    return int(counts[0])


def test_boards_where_perfect_play_circles():
    found = rows("learning_rate_boards", squares=100)
    circles = 0
    for seed in found.board_seed.unique():
        board = random_board(100, 8, 8, random.Random(int(seed)))
        circling = exact.policy_value(board, exact.value_iteration(board).argmax(1)).moves is None
        # these are the boards of the CSV: its perfect player wins exactly on the others
        assert (found[found.board_seed == seed].perfect_wins == (not circling)).all(), seed
        circles += circling
    says(
        f"On {circles} of these boards, perfect play never reaches the goal. The next section "
        "explains why."
    )


def test_sarsa_at_rate_one():
    final = rows(
        "learning_rate_boards", squares=100, algorithm="SARSA", rate=1.0, train_moves=30_000
    )
    assert final.solved.sum() == 0
    says(
        "A learning rate of 1.0 is not good advice in general:",
        "SARSA learns from its own next move, and while it explores, some of those are random. "
        f"With a rate of 1.0 it ended with perfect play on none of the {len(final)} boards.",
    )


def test_real_dice():
    assert DICE_VARIANTS["may pass"][0] == ("move", "pass")
    runs = table("learning_rate_dice_boards")
    moves = runs.train_moves.max()
    share = runs[runs.train_moves == moves].groupby("rate").share.mean()
    # the boards: 50 squares, 5 snakes and 5 ladders, or their optima would not be these
    optima = runs.groupby("board_seed").optimum.first()
    for seed, optimum in optima.items():
        board = random_board(50, 5, 5, random.Random(int(seed)))
        best = exact.solve_dice(board, ("move", "pass")).values[1, 0]
        assert np.isclose(best, optimum), seed
    says(
        "With real dice, where you roll and may only accept or pass, Q-learning at 1.0 reached "
        f"{pct(share[1.0])} of the best possible value and at 0.1 it reached {pct(share[0.1])} "
        f"({len(optima)} boards of 50 squares, {moves:,} moves each)."
    )


# Results: rewards that pay for circling


def follow(square: int, goal: int) -> tuple[int, float]:
    """The die on TRAP that leads from ``square`` to ``goal``, and its reward."""
    moves = [transition(TRAP, square, die) for die in DICE]
    return next((die, m[1]) for die, m in enumerate(moves, 1) if m[0] == goal)


def best_without_snakes() -> tuple[float, int]:
    """Value and length of the best route from square 1 on TRAP that never takes a snake."""
    value, length = {TRAP.n: 0.0}, {TRAP.n: 0}
    for _ in range(TRAP.n):
        for square in range(1, TRAP.n):
            for die in DICE:
                new, reward, _, event = transition(TRAP, square, die)
                if event in ("snake", "invalid") or new not in value:
                    continue
                candidate = reward + GAMMA * value[new]
                if candidate > value.get(square, -np.inf):
                    value[square], length[square] = candidate, length[new] + 1
    return value[1], length[1]


def test_circle_on_the_left_board():
    lap = [follow(a, b)[1] for a, b in ((9, 16), (16, 2), (2, 9))]
    assert lap == [Rewards().ladder, Rewards().snake, Rewards().ladder]
    per_lap = sum(GAMMA**i * r for i, r in enumerate(lap))
    circling = follow(1, 9)[1] + GAMMA * per_lap / (1 - GAMMA**3)
    finishing, moves = best_without_snakes()
    assert circling > finishing
    says(
        "On the board on the left, one lap over squares 9, 16 and 2 climbs two ladders and slides "
        f"down one snake, for {sum(lap):.0f} points. Doing that for ever is worth "
        f"{circling:.1f} points. The best route without snakes reaches the goal in {moves} moves "
        f"and is worth {finishing:.1f}."
    )


def test_agents_circle_too_and_the_clock_does_not_help():
    agents = rows("loops_agents", reward="course rewards")
    clock = table("loops_clock")
    assert not agents.finishes.any() and (clock.moves >= clock.limit - 2).all()
    assert set(agents.board_seed) == set(clock.board_seed)
    says(
        "So the agents did not fail here. They did what the rewards asked for.",
        f"I trained {len(agents)} Q-learning agents on the {agents.board_seed.nunique()} random "
        f"boards where perfect play circles, and all {len(agents)} circled too.",
        "Letting the player see how many moves are left does not cure it: it circles until the "
        f"last moment and needs {clock.extra_moves.mean():.0f} moves more than necessary, on "
        "average.",
    )


def test_step_cost_cures_it():
    charged = loops.STEP_COST
    assert (charged.ladder, charged.snake, charged.normal) == (-1, -1, -1)
    agents = rows("loops_agents", reward="step cost")
    assert (agents.extra_moves == 0).all()
    assert rows("loops", reward="step cost").never_finish.sum() == 0
    says(
        "Charging 1 point for every move, ladders and snakes included, does cure it. All "
        f"{len(agents)} agents trained that way took a shortest route to the goal.",
        "For a perfect player this is guaranteed: circling now costs points for ever, so "
        "reaching the goal is always worth more.",
    )


def test_how_often_depends_on_the_points():
    cells = rows("loops_boards", reward="ladder bonus", gamma=GAMMA).groupby("bonus").loops
    assert cells.sum()[15] == 0
    says(
        "How often it happens depends on the numbers. With 15 points per ladder it happened on "
        f"none of the {cells.count()[15]:,} boards, with 40 on {pct(cells.mean()[40])} of them."
    )


# Results: the race


def test_race_rules_and_solution():
    for board in BOARDS.values():
        race = Duel(board)
        for me, other in race.positions:
            for die in DICE:
                mine = transition(board, me, die)[0]
                sent_back = mine == other and other not in board.ladders.values()
                assert race.move(me, other, die) == (mine, 1 if sent_back else other)
    first = table("duel_solution").set_index("board").first_player
    assert (first[30], first[50], first[100]) == ("wins", "draw", "draw")
    says(
        "In the two-player race, landing on the other player sends them back to square 1, unless "
        "they stand at the top of a ladder. This game can be solved completely by working "
        "backwards from the end. On 30 squares the first player can always win. On 50 and 100 "
        "squares nobody can force a win."
    )


def test_race_figure_and_notebook_player():
    players = rows("duel", board=50).player.nunique()
    opponents = sorted(rows("duel", board=50).opponent.unique())
    assert players == 7 and opponents == ["perfect", "rule"]
    says(
        "![Wins, unfinished games and losses for seven players on 50 squares, against the "
        "rule-based and the perfect player](results/figures/duel.png)",
        "In my notebook, the agent trained against one rule-based player. That player wins if it "
        "can, else sends the opponent back, else goes as far as it can, and makes one move in "
        'five at random. "Q vs rule" in the figure is that agent.',
    )
    assert inspect.signature(train_against).parameters["noise"].default == 1 / 5
    assert "race.rule_player(0.2)" in inspect.getsource(duel.duel)
    assert "train_against(duel, **games)" in inspect.getsource(duel.learned_players)


def test_rule_player_order():
    race = Duel(BOARDS[50])
    player = race.rule_player()
    for me, other in race.positions:
        moves = [race.move(me, other, die) for die in DICE]
        worth = [(mine == race.n, theirs != other, mine) for mine, theirs in moves]
        assert worth[player[race.index(me, other)].argmax()] == max(worth)


def test_notebook_agent_beats_the_player_it_knows():
    wins = rows("duel", player="Q vs rule", opponent="rule").groupby(["board", "seat"]).win
    assert wins.mean().min() > 0.9
    says("It nearly always beats the player it knows, and nothing else can be concluded from that.")


def test_self_play_is_best_against_perfect_but_not_everywhere():
    best = rows("duel", player="Perfect player", opponent="perfect").set_index(["board", "seat"])
    games = rows("duel", opponent="perfect")
    for game in games[games.player.str.startswith("Self-play")].itertuples():
        expected = best.loc[(game.board, game.seat)]
        assert np.allclose([game.win, game.loss], [expected.win, expected.loss], atol=1e-9)
    keeps = rows("duel_keeps", board=100)
    keeps = keeps[keeps.player.str.startswith("Self-play")]
    wrong = 1 - keeps.groupby("player").keeps_reachable_matter.mean()
    (text,) = {pct(share) for share in wrong}
    says(
        "An agent that trained against itself did better. On all three boards, and with every "
        "seed, it got the best result possible against the perfect player. It is still not "
        "perfect everywhere: on 100 squares, among the positions that can come up and where the "
        f"die matters, it picks a wrong one in {text}."
    )


def test_perfect_is_not_the_biggest_winner():
    games = rows("duel", board=30, opponent="rule")
    win = games.groupby(["player", "seat"]).win.mean().groupby("player").mean()
    says(
        '"Perfect" here means never giving away a win or a draw. It does not mean winning most '
        "often against a weak player. On 30 squares the perfect player beats the rule-based one "
        f"in {pct(win['Perfect player'])} of games, and the agent that trained against it in "
        f"{pct(win['Q vs rule'])}."
    )


# Results: new boards


def test_training_and_test_boards():
    pools = table("unseen_pools")
    total = pools.groupby("role").boards.sum()
    drawn = []
    for seed in (*common.TRAIN_POOLS, *common.TEST_POOLS):
        rng = random.Random(seed)
        drawn += [str(random_board(50, 5, 5, rng)) for _ in range(Config().pool)]
    assert not pools.dropped.sum() and len(set(drawn)) == len(drawn) == total.sum()
    says(
        "A table with a value for every square is useless on a new board. A network can cope if "
        "it sees what lies on the squares ahead. I trained on "
        f"{total['train']} boards and tested on {total['test']} others:",
        f"![Share of the best possible points on {total['test']} new boards, for networks, "
        "planners, tables and the simple rule](results/figures/unseen.png)",
    )
    assert rows("unseen", agent="Table, one board").share.max() < 0
    assert rows("unseen", agent="Table, changing boards").share.max() < 0


def test_rule_is_one_line():
    function = ast.parse(inspect.getsource(rules.furthest)).body[0]
    docstring, choose, hand_back = function.body
    assert isinstance(hand_back, ast.Return) and choose.lineno == choose.end_lineno
    for board in (*BOARDS.values(), TRAP):
        policy = rules.furthest(board)
        for square in range(1, board.n):
            ends = [transition(board, square, die)[0] for die in DICE]
            assert ends[policy[square - 1]] == max(ends)
    says(
        "### Networks barely beat one line of code",
        f'"Rule: furthest" is one line of code. Of the {WORDS[len(DICE)]} numbers, it takes the '
        "one that ends highest, after ladders and snakes.",
    )


def test_ppo_against_the_rule():
    runs = rows("unseen", agent="PPO, view 12")
    better = f"{runs.better_than_furthest.mean():.0f}"
    worse = f"{runs.worse_than_furthest.mean():.0f}"
    returns = rows("unseen_boards", agent="PPO, view 12").groupby("board").disc.mean()
    rule = rows("unseen_boards", agent="Furthest").set_index("board")
    ahead = 100 * (returns - rule.disc).sum() / rule.disc_best.sum()
    boards = rows("unseen_boards", agent="PPO, view 12").set_index(["seed", "board"]).disc
    diff = boards - rule.disc.reindex(boards.index, level="board")
    assert diff[diff > 1e-9].mean() > -diff[diff < -1e-9].mean()

    # DQN's lead, paired by board: an interval over the choice of boards holds 0
    dqn = rows("unseen_boards", agent="DQN, view 12").groupby("board").disc.mean()
    lead = (dqn - rule.disc).to_numpy()
    best = rule.disc_best.loc[dqn.index].to_numpy()
    picks = np.random.default_rng(1).integers(len(lead), size=(10_000, len(lead)))
    low, high = np.percentile(100 * lead[picks].sum(1) / best[picks].sum(1), [2.5, 97.5])
    assert low < 0 < high
    says(
        f"A run of PPO with a view of 12 squares did better than that rule on {better} boards and "
        f"worse on {worse}, on average. Where it did better it gained more, so it came out "
        f"{ahead:.1f} percentage points ahead. The lead of DQN, "
        f"{100 * lead.sum() / best.sum():.1f}, is no more than noise."
    )


def test_planner_and_wider_view():
    planner = {view: one("unseen", "share", agent=f"Planner, view {view}") for view in (12, 24)}
    ppo = {view: rows("unseen", view=view) for view in (12, 24)}
    ppo = {view: g[g.agent.str.startswith("PPO")].share.mean() for view, g in ppo.items()}
    assert ppo[24] <= ppo[12] and network_shares().min() > planner[12]
    says(
        "The networks did learn something useful. A planner that calculates the best route "
        f"inside the same 12 squares gets only {pct(planner[12], 1)}, because it has to guess "
        f"what lies beyond. But with 24 squares that planner gets {pct(planner[24], 1)}, and PPO "
        "does not improve at all."
    )


# What changed from my notebook


def test_reproduced_numbers():
    found = table("reproduce")
    assert found.match.all()
    says(f"The new code reproduces all {len(found)} printed numbers that I compared.")


def test_head_start_from_another_board():
    share = table("board_change").set_index(["rate", "table", "episode"]).share
    end = Config().after_episodes
    assert share[0.2, "old", 0] > share[0.2, "empty", 0]
    assert share[0.2, "old", end] < share[0.2, "empty", end]
    assert share[1.0, "old", 0] < share[1.0, "empty", 0]
    assert "episodes=1500, alpha=0.2" in source("notebooks/original_course_notebook.ipynb")
    says(
        '"Experience from another board gives a head start, then holds the agent back." True at '
        f"the notebook's learning rate: after {end} games on the new board, the old table still "
        f"earns only {pct(share[0.2, 'old', end])} of the best points and an empty one "
        f"{pct(share[0.2, 'empty', end])}. At 1.0 there is no head start, and after 20 games the "
        f"old table is far behind ({pct(share[1.0, 'old', 20])} against "
        f"{pct(share[1.0, 'empty', 20])}), but by game {end} it has nearly caught up "
        f"({pct(share[1.0, 'old', end])} against {pct(share[1.0, 'empty', end])})."
    )


def test_sarsa_never_within_one_percent():
    curves = rows("main_curves", board=100, learner="SARSA 0.2")
    assert not curves.near.any()
    says(
        '"On 100 squares, SARSA settles much sooner than Q-learning." I had measured when an '
        "agent stops changing. Measured against perfect play, SARSA never gets within 1%."
    )


def test_potential_shaping_speed():
    def moves(design: str, rate: float) -> float:
        return one("rewards", "median_until_within_3", board="Board 100", design=design, rate=rate)

    says(
        '"Rewarding progress (potential-based shaping) finds a short route much faster." That '
        "depends on the learning rate too. At 0.2 it took "
        f"{moves('Potential shaping', 0.2):,.0f} moves of training to get within 3 moves of the "
        f"shortest route, against {moves('Step cost', 0.2):,.0f} with a cost for every move. At "
        f"1.0 it took {moves('Potential shaping', 1.0):,.0f} against "
        f"{moves('Step cost', 1.0):,.0f}."
    )


def test_summary_holds_the_other_tables():
    summary = source("results/summary.md")
    for section in ("rewards", "noise", "random_dice"):
        assert f"\n## {section}\n" in summary
    assert "may pass" in summary and "one shield" in summary
    noisy = table("noise").groupby(["board", "learner"]).noisy.mean().unstack()
    assert (noisy["SARSA 0.1"] > noisy["Q-learning 0.1"]).all()
    assert (noisy["SARSA 0.1"] > noisy["Q-learning 1.0"]).all()
    says(
        "All tables are in [results/summary.md](results/summary.md), also for the parts I left "
        "out here: other reward designs, permanent random moves (where SARSA is the better "
        "learner), and more on real dice. The raw numbers are in the CSV files next to it."
    )


# Run


def test_python_versions_and_commands():
    project = tomllib.loads(source("pyproject.toml"))["project"]
    assert project["requires-python"] == ">=3.11"
    assert {"deep", "dev"} <= set(project["optional-dependencies"])
    assert {"torch", "stable-baselines3"} == set(project["optional-dependencies"]["deep"])
    assert 'python-version: ["3.11", "3.13", "3.14"]' in source(".github/workflows/ci.yml")
    says(
        "Python 3.11 or newer. I tested it with 3.11 and 3.13 on Windows and 3.14 on Linux.",
        "pip install -e .[dev] ",
        "pip install -e .[deep,dev] ",
        "smartdice run # every experiment, writes results/",
        "smartdice figures # draws results/figures/ from the CSV files",
        "smartdice report --readme README.md # writes results/summary.md and fills the table above",
        "node --test web/*.test.mjs # the page's rules against Python, and the page in a real "
        "browser",
        "Run `smartdice` from the project folder.",
        "`--only loops,duel` picks experiments, which can also run side by side, and `--quick` "
        "uses tiny settings as a smoke test (its numbers mean nothing).",
    )
    assert 'node --test "web/*.test.mjs"' in source(".github/workflows/ci.yml")
    assert {"loops", "duel"} <= set(EXPERIMENTS)
    cli = source("src/smartdice/cli.py")
    assert all(f'"{option}"' in cli for option in ("--only", "--quick", "--readme"))
    assert (ROOT / "web" / "rules.test.mjs").is_file()
    assert (ROOT / "web" / "page.test.mjs").is_file()
    assert re.findall(r"<!-- results:(\w+) -->", README) == ["learners"]


def test_run_time_and_environment():
    seconds = table("main_seconds")
    networks = seconds[seconds.learner.isin(NETWORKS)].seconds.sum()
    networks += table("unseen_seconds").seconds.sum()
    assert 0.4 < networks / (40 * 60) < 0.6
    says("Everything takes about 40 minutes on my 4-core laptop, half of it for the networks.")
    environment = json.loads(source("results/environment.json"))
    assert {"numpy", "torch", "stable-baselines3", "cpu"} <= set(environment)
    says("Library versions and CPU are in [results/environment.json](results/environment.json).")


def test_the_same_command_gives_the_same_files():
    timed = {
        path.stem
        for path in (ROOT / "results").glob("*.csv")
        if any("seconds" in column for column in table(path.stem).columns)
    }
    assert timed == {"main_seconds", "unseen_seconds"}  # test_cli compares a second quick run
    says(
        "The seeds are fixed, so the same command gives the same CSV files on the same setup, "
        "except for the training times."
    )


# How it works


def test_files_in_the_table():
    package = ROOT / "src" / "smartdice"
    listed = re.findall(r"`(\w+\.py|\w+/)`", README.split("| File in `src/smartdice`")[1])
    names = "board exact duel tabular deep rules envs".split()
    assert listed[:8] == [f"{name}.py" for name in names] + ["experiments/"]
    assert all((package / name).exists() for name in listed[:8])
    assert "def value_iteration" in source("src/smartdice/exact.py")
    assert "stable_baselines3" in source("src/smartdice/deep.py")
    assert "stable_baselines3" not in source("src/smartdice/tabular.py")
    assert "gym.Env" in source("src/smartdice/envs.py")
    says(
        "Rules, boards and rewards. The only place that knows how a die moves you",
        "The answer key: value iteration, and the exact value of any strategy, also one that "
        "circles",
        "The race: solved backwards from the end, with exact winning chances for any two players",
        "Q-learning and SARSA are my own code, the networks use Stable-Baselines3",
        "The simple rule and the planner, which see only what a network sees",
        "The games as Gymnasium environments",
        "One file per question",
        "No simulated averages. Gaps, winning chances and the results of races are calculated, "
        "not estimated from sample games.",
    )


def test_held_out_seeds():
    cfg = Config()
    circles = table("loops_boards").board_seed.unique()
    rate = rows("learning_rate_boards", squares=100).board_seed.unique()
    says(
        f"New boards for testing. The {len(rate)} boards for the learning rate and the "
        f"{len(circles):,} for the circles come from random seeds that I had not used while "
        "developing."
    )
    size = max(cfg.held_out, cfg.dice_boards, cfg.loop_boards)
    held_out = [set(range(first, first + size)) for first in common.HELD_OUT.values()]
    assert len(set().union(*held_out)) == size * len(held_out)
    other = max(cfg.seeds, cfg.pairs, cfg.reward_seeds, cfg.held_out, size)
    assert min(common.HELD_OUT.values()) > max(other, *common.TRAIN_POOLS, *common.TEST_POOLS)
    assert set(circles) <= set().union(*held_out) and set(rate) <= set().union(*held_out)


def test_javascript_port_is_compared():
    fixtures = json.loads(source("web/fixtures.json"))
    assert {n: len(d["label"]) for n, d in fixtures["duel"].items()} == {
        str(n): n * n for n in BOARDS
    }
    checks = source("web/rules.test.mjs")
    assert f"assert.equal(fixtures.boards.length, {len(fixtures['boards'])});" in checks
    assert "want.label" in checks and "want.perfect[state]" in checks
    says(
        "The web page has its own copy in JavaScript. Tests compare it with the Python solvers "
        f"on {len(fixtures['boards'])} boards and on every position of the "
        f"{WORDS[len(fixtures['duel'])]} races."
    )


# What I learned, limitations, references, license


def test_lessons():
    assert (learners().wins == 1).all()
    furthest = one("unseen", "share", agent="Furthest")
    says(
        "Without it, a win rate of 100% looked like success for every agent.",
        "Check what your rewards pay for. They can pay for something you did not mean.",
        "Test an agent against more than the opponent it trained with.",
        f"{pct(network_shares().min())} sounds good until one line of code gets "
        f"{pct(furthest, 1)}.",
    )


def test_limitations():
    seeds = [rows("unseen", agent=f"{name}, view 12").seed.nunique() for name in NETWORKS]
    seeds += [learners(board=100, learner=name).seed.nunique() for name in NETWORKS]

    def kind(board):
        return board.n, len(board.snakes), len(board.ladders)

    (small,) = {kind(common.make_pool(0, 1)[0][0])}  # test_real_dice checks the dice boards
    (large,) = {kind(loops.loop_board(0)), kind(learning_rate.held_out_board(100, 0))}
    assert kind(learning_rate.held_out_board(50, 0)) == small
    assert (small[0], large[0], small[1], large[1]) == (50, 100, small[2], large[2])
    dice = table("learning_rate_dice").set_index(["rate", "train_moves"]).mean_share
    assert dice[1.0, 300_000] < dice[0.1, 300_000]
    says(
        "These games are small enough to compute perfect play. Large ones are not. And where "
        "chance plays a part, a learning rate of 1.0 is a bad idea.",
        "I used the notebook's settings for the networks and did not tune them, and trained each "
        f"only {min(seeds)} to {max(seeds)} times. This is not a ranking of algorithms.",
        f"The random boards of one size are all of one kind: {small[1]} snakes and {small[2]} "
        f"ladders on {small[0]} squares (networks, real dice), {large[1]} of each on {large[0]} "
        "(learning rate, circles). Other kinds will give other percentages.",
    )
    notebook = source("notebooks/original_course_notebook.ipynb")
    assert "learning_rate=1e-3, n_steps=128, batch_size=128, n_epochs=8, ent_coef=0.05" in notebook


def linked_file(target):
    """What a link of the README leads to. The badge leads to a page on GitHub, made from a file."""
    name = target.removeprefix("../../actions/workflows/").removesuffix("/badge.svg")
    return ROOT / (target if name == target else f".github/workflows/{name}")


def test_links_and_license():
    links = re.findall(r"\]\(([^)]+)\)", README)
    assert len(links) >= 10
    for link in links:
        assert linked_file(link).is_file(), link
    assert source("LICENSE").startswith("MIT License")
    says(
        "This began as a course project. The original notebook is in "
        "[notebooks/](notebooks/original_course_notebook.ipynb), unchanged except for the "
        "removed name field.",
        "[MIT](LICENSE).",
    )
    cells = json.loads(source("notebooks/original_course_notebook.ipynb"))["cells"]
    text = "".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "markdown")
    assert not re.search(r"(?im)^\W*(student |your )?(name|student (id|number))\b\W*:", text)
