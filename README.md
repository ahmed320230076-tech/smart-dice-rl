# Smart dice

[![tests](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

Snakes and ladders, except that you choose the number on the die. Five reinforcement learning (RL)
algorithms learn the three boards from my course easily: all 225 trained agents win. So winning does
not show which of them are good.

The game is small enough to compute perfect play exactly. I used that as an answer key and graded
every agent against it:

1. **One number made Q-learning perfect.** With the learning rate from my course notebook (0.2), it
   found perfect play on 173 of 200 random boards of 100 squares. With 1.0 it found it on all 200,
   and much sooner.
2. **The rewards paid the perfect player to never finish.** The course gives 20 points for every
   ladder. On 44 of 1,000 random boards the best strategy is then to go round in circles for ever.
3. **An agent that won 99.6% of its games was weak.** In a two-player race on 50 squares, it nearly
   always beat the player it had trained against. Against a perfect player it lost every game when
   it moved first, and 83% when it moved second.
4. **Neural networks barely beat one line of code.** On 200 boards they had never seen, they earned
   97.0 to 97.7% of the best possible points, averaged over three runs each. Always going as far as
   the die allows earned 96.8%.

![Animation of the web page: the perfect player walks round squares 9, 16 and 2 for ever and never reaches the goal](web/demo.gif)

**Play it.** Download the project and open `web/index.html` in a browser. There is nothing to
install, and it loads nothing from the internet. You can play alone, race the trained agents or the
perfect player, or change the rewards and watch the perfect player start to circle.

## The game

You start on square 1 and pick a number from 1 to 6 for every move. Ladders take you up, snakes take
you down. The course set these rewards:

| Reach the goal | Climb a ladder | Slide down a snake | Any other move | Too far (you stay) |
|---|---|---|---|---|
| +100 | +20 | -20 | -1 | -10 |

Points lose 5% of their value with every move (a discount factor of 0.95), so sooner is better. A
game is lost after half as many moves as the board has squares.

An agent's **gap** is what it misses: the perfect player's points minus its own, computed exactly
from square 1. A gap of 0 means perfect play from the start of the game.

## Results

### One number made Q-learning perfect

<!-- results:learners -->
| Player | Perfect on 30 squares | on 50 | on 100 | Average gap on 100 | Moves until near-perfect on 100 | Wins, all boards |
|---|---|---|---|---|---|---|
| Q-learning, rate 1.0 | 20/20 | 20/20 | 20/20 | 0.00 | 1,856 | 100.0 % |
| Q-learning, rate 0.2 | 20/20 | 19/20 | 17/20 | 0.68 | 15,912 | 100.0 % |
| SARSA, rate 0.2 | 20/20 | 17/20 | 0/20 | 4.86 | never | 100.0 % |
| DQN | 5/5 | 5/5 | 5/5 | 0.00 | 5,432 | 100.0 % |
| A2C | 5/5 | 4/5 | 0/5 | 4.50 | never | 100.0 % |
| PPO | 5/5 | 4/5 | 5/5 | 0.00 | 18,552 | 100.0 % |
| Rule: go as far as you can | yes | yes | no | 4.50 | - | 100.0 % |
<!-- /results -->

These are the three boards from the course. On each one, every learner played the same number of
moves: 15,000, 25,000 and 40,000. Q-learning and SARSA keep a table of values and were trained 20
times each; the three neural networks (DQN, A2C, PPO) 5 times each. "Perfect" counts the runs that
ended with a gap of 0. "Near-perfect" means losing at most 1% of the points, and staying there; that
column shows the median run.

![Mean gap to the perfect player during training, for six learners on three boards](results/figures/gap_curves.png)

The simple rule in the last row is already perfect on the two smaller boards, so they are too easy
to say much. On 100 squares, all A2C runs and 19 of 20 SARSA runs score exactly what that rule
scores.

A learning rate of 1.0 means that new experience replaces the old estimate completely. That is the
textbook choice when nothing is left to chance, as here: the same die on the same square always does
the same thing. To check that this was not luck, I tried it on 200 new random boards of 100 squares:

![Share of random boards solved exactly, by learning rate, for Q-learning and SARSA](results/figures/learning_rate.png)

On 6 of these boards, perfect play never reaches the goal. The next section explains why.

A learning rate of 1.0 is not good advice in general:

- **SARSA** learns from its own next move, and while it explores, some of those are random. With a
  rate of 1.0 it ended with perfect play on none of the 200 boards.
- **With real dice**, where you roll and may only accept or pass, Q-learning at 1.0 reached 71% of
  the best possible value and at 0.1 it reached 98% (50 boards of 50 squares, 300,000 moves each).

### The rewards paid the perfect player to never finish

![Left: the circle on the trap board. Right: share of boards never finished, by points per ladder](results/figures/loops.png)

On the board on the left, one lap over squares 9, 16 and 2 climbs two ladders and slides down one
snake, for 20 points. Doing that for ever is worth 146.9 points. The best route without snakes
reaches the goal in 4 moves and is worth 142.8.

So the agents did not fail here. They did what the rewards asked for. I trained 220 Q-learning agents
on the 44 random boards where perfect play circles, and all 220 circled too. Letting the player see
how many moves are left does not cure it: it circles until the last moment and needs 39 moves more
than necessary, on average.

Charging 1 point for every move, ladders and snakes included, does cure it. All 220 agents trained
that way took a shortest route to the goal. For a perfect player this is guaranteed: circling now
costs points for ever, so reaching the goal is always worth more.

How often it happens depends on the numbers. With 15 points per ladder it happened on none of the
1,000 boards, with 40 on 65% of them.

### Winning 99.6% of the time was no sign of strength

In the two-player race, landing on the other player sends them back to square 1, unless they stand at
the top of a ladder. This game can be solved completely by working backwards from the end. On 30
squares the first player can always win. On 50 and 100 squares nobody can force a win.

![Wins, unfinished games and losses for seven players on 50 squares, against the rule-based and the perfect player](results/figures/duel.png)

In my notebook, the agent trained against one rule-based player. That player wins if it can, else
sends the opponent back, else goes as far as it can, and makes one move in five at random. "Q vs
rule" in the figure is that agent. It nearly always beats the player it knows, and nothing else can
be concluded from that.

An agent that trained against itself did better. On all three boards, and with every seed, it got
the best result possible against the perfect player. It is still not perfect everywhere: on 100
squares, among the positions that can come up and where the die matters, it picks a wrong one in 12%.

"Perfect" here means never giving away a win or a draw. It does not mean winning most often against
a weak player. On 30 squares the perfect player beats the rule-based one in 70% of games, and the
agent that trained against it in 97%.

### Networks barely beat one line of code

A table with a value for every square is useless on a new board. A network can cope if it sees what
lies on the squares ahead. I trained on 500 boards and tested on 200 others:

![Share of the best possible points on 200 new boards, for networks, planners, tables and the simple rule](results/figures/unseen.png)

"Rule: furthest" is one line of code. Of the six numbers, it takes the one that ends highest, after
ladders and snakes. A run of PPO with a view of 12 squares did better than that rule on 24 boards and
worse on 31, on average. Where it did better it gained more, so it came out 0.8 percentage points
ahead. The lead of DQN, 0.2, is no more than noise.

The networks did learn something useful. A planner that calculates the best route inside the same 12
squares gets only 95.8%, because it has to guess what lies beyond. But with 24 squares that planner
gets 99.9%, and PPO does not improve at all.

## What changed from my notebook

The new code reproduces all 33 printed numbers that I compared. Some conclusions needed a second look:

- **"Experience from another board gives a head start, then holds the agent back."** True at the
  notebook's learning rate: after 300 games on the new board, the old table still earns only 88% of
  the best points and an empty one 95%. At 1.0 there is no head start, and after 20 games the old
  table is far behind (69% against 94%), but by game 300 it has nearly caught up (99% against 100%).
- **"On 100 squares, SARSA settles much sooner than Q-learning."** I had measured when an agent stops
  changing. Measured against perfect play, SARSA never gets within 1%.
- **"Rewarding progress (potential-based shaping) finds a short route much faster."** That depends on
  the learning rate too. At 0.2 it took 424 moves of training to get within 3 moves of the shortest
  route, against 3,536 with a cost for every move. At 1.0 it took 664 against 1,012.

All tables are in [results/summary.md](results/summary.md), also for the parts I left out here: other
reward designs, permanent random moves (where SARSA is the better learner), and more on real dice.
The raw numbers are in the CSV files next to it.

## Run

Python 3.11 or newer. I tested it with 3.11 and 3.13 on Windows and 3.14 on Linux.

```bash
pip install -e .[dev]            # the game, the solvers, the tables and the tests
pip install -e .[deep,dev]       # adds PyTorch and Stable-Baselines3 for the neural networks

smartdice run                    # every experiment, writes results/
smartdice figures                # draws results/figures/ from the CSV files
smartdice report --readme README.md   # writes results/summary.md and fills the table above

pytest
node --test web/*.test.mjs       # the page's rules against Python, and the page in a real browser
```

Run `smartdice` from the project folder. Everything takes about 40 minutes on my 4-core laptop, half
of it for the networks. `--only loops,duel` picks experiments, which can also run side by side, and
`--quick` uses tiny settings as a smoke test (its numbers mean nothing).

The seeds are fixed, so the same command gives the same CSV files on the same setup, except for the
training times. Library versions and CPU are in [results/environment.json](results/environment.json).

## How it works

| File in `src/smartdice` | What it does |
|---|---|
| `board.py` | Rules, boards and rewards. The only place that knows how a die moves you |
| `exact.py` | The answer key: value iteration, and the exact value of any strategy, also one that circles |
| `duel.py` | The race: solved backwards from the end, with exact winning chances for any two players |
| `tabular.py`, `deep.py` | The learners. Q-learning and SARSA are my own code, the networks use Stable-Baselines3 |
| `rules.py` | The simple rule and the planner, which see only what a network sees |
| `envs.py` | The games as Gymnasium environments |
| `experiments/` | One file per question |

- **No simulated averages.** Gaps, winning chances and the results of races are calculated, not
  estimated from sample games.
- **New boards for testing.** The 200 boards for the learning rate and the 1,000 for the circles come
  from random seeds that I had not used while developing.
- **Two versions of the rules.** The web page has its own copy in JavaScript. Tests compare it with
  the Python solvers on 24 boards and on every position of the three races.

## What I learned

- **If you can work out the right answer, do it first.** Without it, a win rate of 100% looked like
  success for every agent.
- **Check what your rewards pay for.** They can pay for something you did not mean.
- **Test an agent against more than the opponent it trained with.**
- **Compare a network with the simplest rule you can think of.** 97% sounds good until one line of
  code gets 96.8%.

## Limitations

- These games are small enough to compute perfect play. Large ones are not. And where chance plays a
  part, a learning rate of 1.0 is a bad idea.
- I used the notebook's settings for the networks and did not tune them, and trained each only 3 to 5
  times. This is not a ranking of algorithms.
- The random boards of one size are all of one kind: 5 snakes and 5 ladders on 50 squares (networks,
  real dice), 8 of each on 100 (learning rate, circles). Other kinds will give other percentages.

## References

- Mnih et al. (2015), Human-level control through deep reinforcement learning (DQN), Nature 518.
- Mnih et al. (2016), Asynchronous methods for deep reinforcement learning (A3C, of which A2C is a
  variant), ICML.
- Ng, Harada and Russell (1999), Policy invariance under reward transformations, ICML.
- Raffin et al. (2021), Stable-Baselines3, JMLR 22.
- Randløv and Alstrøm (1998), Learning to drive a bicycle using reinforcement learning and shaping,
  ICML. Their bicycle also learned to ride in circles, because of its rewards.
- Schulman et al. (2017), Proximal policy optimization algorithms (PPO), arXiv:1707.06347.
- Sutton and Barto (2018), Reinforcement Learning: An Introduction, MIT Press.
- Towers et al. (2024), Gymnasium, arXiv:2407.17032.

This began as a course project. The original notebook is in
[notebooks/](notebooks/original_course_notebook.ipynb), unchanged except for the removed name field.

## License

[MIT](LICENSE).
