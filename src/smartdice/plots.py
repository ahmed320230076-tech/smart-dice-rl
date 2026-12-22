"""Figures drawn from the saved CSV files only. Nothing is solved or trained here."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {
    "Q-learning 1.0": "#143f7a",
    "Q-learning 0.2": "#257de0",
    "SARSA 0.2": "#f47230",
    "DQN": "#00b894",
    "A2C": "#f2a600",
    "PPO": "#d6568c",
}
ALGO_COLOR = {"Q-learning": "#257de0", "SARSA": "#f47230"}
LADDER, SNAKE = "#2e9e4f", "#d9443f"
GAMMA_STYLE = [("#8bbcf0", "o"), ("#257de0", "s"), ("#143f7a", "^")]
OUTCOME = (("win", "#257de0"), ("nobody", "#c9c9c9"), ("loss", "#f47230"))

STYLE = {
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 11,
    "axes.titlelocation": "left",
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.dpi": 150,
}


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)  # only once there is a figure to put there
    fig.savefig(path, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def _whole(percent: float) -> str:
    """A whole number, except that 99.6 must not look like a perfect 100."""
    return f"{percent:.1f}" if 99.5 <= percent < 99.95 else f"{percent:.0f}"


def _grid(ax, axis="y") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def gap_curves(out: Path, fig_dir: Path) -> None:
    curves = pd.read_csv(out / "main_curves.csv")
    main = pd.read_csv(out / "main.csv")
    boards = list(dict.fromkeys(curves.board))
    fig, axes = plt.subplots(1, len(boards), figsize=(11, 4.1), sharey=True, squeeze=False)
    for ax, board in zip(axes[0], boards):
        rows = curves[curves.board == board]
        for learner, color in COLOR.items():
            g = rows[rows.learner == learner].groupby("train_moves").gap.mean()
            ax.plot(g.index, g.values, color=color, linewidth=1.8, label=learner)
        rule = main[(main.board == board) & (main.learner == "Furthest")].gap.iloc[0]
        ax.axhline(rule, color=MUTED, linewidth=1, linestyle="--", label="rule: furthest")
        if rule < 1e-6:  # the line then hides under the zero gridline: say so
            ax.annotate(
                "furthest is optimal here (dashed, at 0)",
                (110, 0),
                xytext=(0, -4),
                textcoords="offset points",
                va="top",
                fontsize=8,
                color=MUTED,
            )
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(bottom=-0.5)  # room for the note under the zero line
        ax.set_title(f"Board of {board} squares")
        ax.set_xlabel("moves played (log scale)")
        _grid(ax)
    axes[0, 0].set_ylabel("mean gap to the perfect player\n(0 = optimal; linear below 1, then log)")
    ticks = [0, 0.5, 1, 3, 10, 30, 100, 300]
    top = axes[0, 0].get_ylim()[1]
    axes[0, 0].set_yticks([t for t in ticks if t <= top])
    axes[0, 0].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9)
    seeds = curves.groupby(["board", "learner"]).seed.nunique()
    fig.suptitle(
        f"Gap of the greedy policy during training (mean of {seeds.min()} to {seeds.max()} seeds)",
        x=0.01,
        ha="left",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, fig_dir / "gap_curves.png")


def learning_rate(out: Path, fig_dir: Path) -> None:
    df = pd.read_csv(out / "learning_rate.csv")
    df = df[df.squares == 100]
    points = sorted(df.train_moves.unique())
    rates = sorted(df.rate.unique())
    fig, axes = plt.subplots(1, len(points), figsize=(10, 3.9), sharey=True, squeeze=False)
    for ax, moves in zip(axes[0], points):
        for algo, color in ALGO_COLOR.items():
            g = df[(df.algorithm == algo) & (df.train_moves == moves)].set_index("rate")
            share = [100 * g.solved_share[r] for r in rates]
            ax.plot(range(len(rates)), share, color=color, marker="o", linewidth=2, label=algo)
            other = "SARSA" if algo == "Q-learning" else "Q-learning"
            o = df[(df.algorithm == other) & (df.train_moves == moves)].set_index("rate")
            for x, (rate, value) in enumerate(zip(rates, share)):
                above = value >= 100 * o.solved_share[rate]
                # a steep line leaving on the label's side would cross it: step to the left
                rise = share[min(x + 1, len(share) - 1)] - value
                aside = rise > 10 if above else rise < -10
                ax.annotate(
                    f"{value:g}",
                    (x, value),
                    xytext=(-3 if aside else 0, 7 if above else -13),
                    textcoords="offset points",
                    ha="right" if aside else "center",
                    fontsize=8.5,
                    color=color,
                )
        ax.set_xticks(range(len(rates)), [f"{r:g}" for r in rates])
        ax.set_xlim(-0.55, len(rates) - 0.6)
        ax.set_title(f"after {moves:,} moves")
        ax.set_xlabel("learning rate")
        _grid(ax)
    axes[0, 0].set_ylim(-8, 108)
    axes[0, 0].set_ylabel("boards solved exactly (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2)
    fig.suptitle(
        f"Share of {df.boards.max()} random 100-square boards solved exactly",
        x=0.01,
        ha="left",
        fontsize=12,
    )
    fig.tight_layout()
    _save(fig, fig_dir / "learning_rate.png")


def _parse_jumps(text: str) -> dict:
    return {int(a): int(b) for a, b in (pair.split(">") for pair in str(text).split(";"))}


def _xy(square: int, columns: int = 10):
    row, col = divmod(square - 1, columns)
    return (col if row % 2 == 0 else columns - 1 - col), row


def draw_board(ax, n: int, ladders: dict, snakes: dict, circle: list) -> None:
    """A serpentine board with the moves of ``circle`` drawn as dark arrows."""
    for square in range(1, n + 1):
        x, y = _xy(square)
        fill = "#ffe08a" if square == n else "#dbeafc" if square in circle else "white"
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fc=fill, ec="#cccccc", lw=0.8))
        ax.text(x - 0.43, y + 0.42, str(square), fontsize=8, color=MUTED, va="top")
    jumps = {**ladders, **snakes}
    landings = []
    for here, there in zip(circle, circle[1:] + circle[:1]):
        hit = [j for j, end in jumps.items() if end == there and 1 <= j - here <= 6]
        landings.append((here, there if 1 <= there - here <= 6 else hit[0], there))
    used = {landing for _, landing, there in landings if landing != there}
    for start, end in jumps.items():
        color = LADDER if start in ladders else SNAKE
        ax.add_patch(
            FancyArrowPatch(
                _xy(start),
                _xy(end),
                arrowstyle="-|>",
                mutation_scale=14,
                color=color,
                lw=4 if start in used else 2.5,
                alpha=0.95 if start in used else 0.3,
                shrinkA=3,
                shrinkB=3,
            )
        )
    for here, landing, _ in landings:
        ax.add_patch(
            FancyArrowPatch(
                _xy(here),
                _xy(landing),
                arrowstyle="-|>",
                mutation_scale=14,
                connectionstyle="arc3,rad=-0.45",
                color=INK,
                lw=1.6,
                linestyle=(0, (4, 2)),
                shrinkA=6,
                shrinkB=6,
                zorder=5,
            )
        )
    for square in circle:
        x, y = _xy(square)
        ax.plot(x, y, "o", ms=9, color=INK, zorder=6)
    ax.set(xlim=(-0.55, 9.55), ylim=(-0.55, (n - 1) // 10 + 0.55), aspect="equal")
    ax.axis("off")


def loops(out: Path, fig_dir: Path) -> None:
    circles = pd.read_csv(out / "loops_circles.csv")
    trap = circles[circles.board == "Trap"].iloc[0]
    df = pd.read_csv(out / "loops.csv")
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.15, 1]}
    )
    circle = [int(s) for s in str(trap.circle).split()]
    draw_board(
        left, int(trap.squares), _parse_jumps(trap.ladders), _parse_jumps(trap.snakes), circle
    )
    left.set_title(
        "Trap board: the circle of the perfect player\n(20 points per ladder, gamma 0.95)"
    )
    keys = [
        Line2D([], [], color=INK, linestyle=(0, (4, 2)), label="die chosen"),
        Line2D([], [], color=LADDER, lw=3, label="ladder"),
        Line2D([], [], color=SNAKE, lw=3, label="snake"),
    ]
    left.legend(handles=keys, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3)

    bonus = df[df.reward == "ladder bonus"]
    for (gamma, g), (color, marker) in zip(bonus.groupby("gamma"), GAMMA_STYLE):
        right.plot(
            g.bonus,
            100 * g.share,
            color=color,
            marker=marker,
            linewidth=2,
            label=f"gamma {gamma:g}",
        )
    step = df[df.reward == "step cost"].share.max()
    right.plot(
        bonus.bonus.unique(),
        np.full(bonus.bonus.nunique(), 100 * step),
        color=MUTED,
        linestyle=":",
        linewidth=2,
        label="step cost (worst gamma)",
    )
    right.axvline(20, color=MUTED, linewidth=0.8)
    right.annotate(
        "course: 20",
        (20, 1),
        xycoords=("data", "axes fraction"),
        xytext=(4, -10),
        textcoords="offset points",
        fontsize=9,
        color=MUTED,
    )
    right.set_xlabel("points per ladder (a snake costs 20)")
    right.set_ylabel("boards never finished (%)")
    right.set_title(f"Perfect player on {df.boards.max():,} random 100-square boards")
    right.legend(loc="upper left")
    _grid(right)
    fig.tight_layout()
    _save(fig, fig_dir / "loops.png")


def _duel_figure(df: pd.DataFrame, boards: list, path: Path) -> None:
    """One row per board, one panel per opponent."""
    players = list(dict.fromkeys(df.player))
    opponents = [
        ("rule", "against the rule player (20 % random)"),
        ("perfect", "against the perfect player"),
    ]
    height = 2.5 * len(boards) + 0.8
    fig, axes = plt.subplots(len(boards), 2, figsize=(10.5, height), sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    for r, board in enumerate(boards):
        for col, (opponent, label) in enumerate(opponents):
            ax = axes[r, col]
            g = df[(df.board == board) & (df.opponent == opponent)]
            means = g.groupby("player")[["win", "nobody", "loss"]].mean().loc[players] * 100
            left = np.zeros(len(players))
            for outcome, color in OUTCOME:
                width = means[outcome].to_numpy()
                ax.barh(range(len(players)), width, left=left, color=color, height=0.72)
                for y, (w, start) in enumerate(zip(width, left)):
                    if w >= 9:
                        ax.text(
                            start + w / 2,
                            y,
                            _whole(w),
                            ha="center",
                            va="center",
                            fontsize=8.5,
                            color="white" if outcome == "win" else INK,
                        )
                left += width
            ax.set_title(f"{board} squares, {label}", fontsize=10)
            ax.set_xlim(0, 100)
            ax.tick_params(axis="y", length=0)
    axes[0, 0].set_yticks(range(len(players)), players)
    axes[0, 0].invert_yaxis()
    for ax in axes[-1]:
        ax.set_xlabel("share of games (%)")
    keys = [Rectangle((0, 0), 1, 1, color=c) for _, c in OUTCOME]
    fig.legend(keys, ["wins", "nobody finishes", "loses"], loc="lower center", ncol=3)
    fig.suptitle(
        "Outcome of the race for each player (exact; mean of both seats and of all seeds)",
        x=0.01,
        ha="left",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.33 / height, 1, 1))  # keep the legend clear of the labels
    _save(fig, path)


def duel(out: Path, fig_dir: Path) -> None:
    """The 50-square board alone (duel.png) and all boards (duel_all.png)."""
    df = pd.read_csv(out / "duel.csv")
    _duel_figure(df, [50], fig_dir / "duel.png")
    _duel_figure(df, list(dict.fromkeys(df.board)), fig_dir / "duel_all.png")


ZOOM = (94, 100.5)


def unseen(out: Path, fig_dir: Path) -> None:
    df = pd.read_csv(out / "unseen.csv")
    agents = list(dict.fromkeys(df.agent))
    means = df.groupby("agent").share.mean()
    agents = sorted(agents, key=lambda a: means[a])
    rule = means["Furthest"]
    fig, (full, zoom) = plt.subplots(
        1, 2, figsize=(11, 0.36 * len(agents) + 1.5), sharey=True, width_ratios=[1.25, 1]
    )
    for y, agent in enumerate(agents):
        g = df[df.agent == agent]
        color = COLOR.get(agent.split(",")[0], MUTED)
        for ax in (full, zoom):
            ax.plot(100 * g.share, np.full(len(g), y), "o", color=color, ms=7, alpha=0.75, mew=0)
        zoom.annotate(
            f"{100 * means[agent]:.1f}",
            (1.02, y),
            xycoords=("axes fraction", "data"),
            va="center",
            fontsize=9,
        )
    for ax in (full, zoom):
        ax.axvline(100 * rule, color=MUTED, linestyle="--", linewidth=1)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("share of the optimal return (%)")
        _grid(ax, "x")
    zoom.set_xlim(ZOOM)
    names = ["Rule: furthest" if a == "Furthest" else a for a in agents]
    full.set_yticks(range(len(agents)), names)
    full.set_title("All players, one dot per run")
    zoom.set_title(f"Zoom: {ZOOM[0]} to 100 % (at right: mean)")
    fig.suptitle(
        f"Return on {df.boards.max()} unseen boards (dashed line: the rule furthest)",
        x=0.01,
        ha="left",
        fontsize=12,
    )
    fig.tight_layout()
    _save(fig, fig_dir / "unseen.png")


FIGURES = (gap_curves, learning_rate, loops, duel, unseen)


def make_figures(out: Path) -> bool:
    """Draw every figure whose CSV files are there. False if there was none."""
    fig_dir = Path(out) / "figures"
    drawn = 0
    with plt.rc_context(STYLE):
        for draw in FIGURES:
            try:
                draw(Path(out), fig_dir)
                drawn += 1
            except FileNotFoundError as error:  # that experiment has not been run
                print(f"{draw.__name__}: skipped, {Path(error.filename).name} is missing")
    if drawn:
        print(f"figures written to {fig_dir.name}/")
    return drawn > 0
