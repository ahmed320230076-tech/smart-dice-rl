# Result tables

Generated from the CSV files by `smartdice report`.

Definitions:

* **gap** = V*(1) - V_policy(1): the exact value of the perfect player minus that of the agent's
  greedy policy, from square 1, with no move limit, the course's rewards and gamma 0.95.
* **solved exactly**: gap below 1e-6. **near**: gap at most 1 % of V*(1).
* **wins**: reaches the goal within n // 2 moves on a board of n squares.
* **moves until near**: the first checkpoint from which every later one is near; "never" if the
  last one is not. It is measured against the true optimum, not against the agent's own plateau.

## learners

| Player | Perfect on 30 squares | on 50 | on 100 | Average gap on 100 | Moves until near-perfect on 100 | Wins, all boards |
|---|---|---|---|---|---|---|
| Q-learning, rate 1.0 | 20/20 | 20/20 | 20/20 | 0.00 | 1,856 | 100.0 % |
| Q-learning, rate 0.2 | 20/20 | 19/20 | 17/20 | 0.68 | 15,912 | 100.0 % |
| SARSA, rate 0.2 | 20/20 | 17/20 | 0/20 | 4.86 | never | 100.0 % |
| DQN | 5/5 | 5/5 | 5/5 | 0.00 | 5,432 | 100.0 % |
| A2C | 5/5 | 4/5 | 0/5 | 4.50 | never | 100.0 % |
| PPO | 5/5 | 4/5 | 5/5 | 0.00 | 18,552 | 100.0 % |
| Rule: go as far as you can | yes | yes | no | 4.50 | - | 100.0 % |

## main

| Board | Player | Training moves | Solved exactly | Near | Mean gap | Wins | Mean moves | Wins from other starts | Moves until near, median |
|---|---|---|---|---|---|---|---|---|---|
| 30 | Random | - | - | - | 102.44 | 65.1 % | 11.6 | 77.6 % | - |
| 30 | Furthest | - | 1/1 | 1/1 | 0.00 | 100.0 % | 3.0 | 100.0 % | - |
| 30 | Perfect player | - | 1/1 | 1/1 | 0.00 | 100.0 % | 3.0 | 100.0 % | - |
| 30 | Fewest moves | - | 1/1 | 1/1 | 0.00 | 100.0 % | 3.0 | 100.0 % | - |
| 30 | Q-learning 0.2 | 15,000 | 20/20 | 20/20 | 0.00 | 100.0 % | 3.0 | 100.0 % | 468 (0 never) |
| 30 | Q-learning 1.0 | 15,000 | 20/20 | 20/20 | 0.00 | 100.0 % | 3.0 | 100.0 % | 264 (0 never) |
| 30 | SARSA 0.2 | 15,000 | 20/20 | 20/20 | 0.00 | 100.0 % | 3.0 | 100.0 % | 204 (0 never) |
| 30 | DQN | 15,000 | 5/5 | 5/5 | 0.00 | 100.0 % | 3.0 | 97.1 % | 2824 (0 never) |
| 30 | A2C | 15,000 | 5/5 | 5/5 | 0.00 | 100.0 % | 3.0 | 96.4 % | 7888 (0 never) |
| 30 | PPO | 15,000 | 5/5 | 5/5 | 0.00 | 100.0 % | 3.0 | 97.9 % | 1152 (0 never) |
| 50 | Random | - | - | - | 107.65 | 87.8 % | 17.1 | 94.8 % | - |
| 50 | Furthest | - | 1/1 | 1/1 | 0.00 | 100.0 % | 6.0 | 100.0 % | - |
| 50 | Perfect player | - | 1/1 | 1/1 | 0.00 | 100.0 % | 6.0 | 100.0 % | - |
| 50 | Fewest moves | - | 0/1 | 0/1 | 14.17 | 100.0 % | 5.0 | 100.0 % | - |
| 50 | Q-learning 0.2 | 25,000 | 19/20 | 19/20 | 0.43 | 100.0 % | 6.0 | 100.0 % | 6992 (1 never) |
| 50 | Q-learning 1.0 | 25,000 | 20/20 | 20/20 | 0.00 | 100.0 % | 6.0 | 100.0 % | 728 (0 never) |
| 50 | SARSA 0.2 | 25,000 | 17/20 | 17/20 | 2.42 | 100.0 % | 5.9 | 100.0 % | 10688 (3 never) |
| 50 | DQN | 25,000 | 5/5 | 5/5 | 0.00 | 100.0 % | 6.0 | 98.3 % | 3968 (0 never) |
| 50 | A2C | 25,000 | 4/5 | 4/5 | 0.93 | 100.0 % | 6.2 | 97.9 % | 25000 (1 never) |
| 50 | PPO | 25,000 | 4/5 | 4/5 | 0.93 | 100.0 % | 6.2 | 97.9 % | 5264 (1 never) |
| 100 | Random | - | - | - | 129.71 | 82.6 % | 35.4 | 93.2 % | - |
| 100 | Furthest | - | 0/1 | 0/1 | 4.50 | 100.0 % | 10.0 | 100.0 % | - |
| 100 | Perfect player | - | 1/1 | 1/1 | 0.00 | 100.0 % | 12.0 | 100.0 % | - |
| 100 | Fewest moves | - | 0/1 | 0/1 | 17.89 | 100.0 % | 9.0 | 100.0 % | - |
| 100 | Q-learning 0.2 | 40,000 | 17/20 | 17/20 | 0.68 | 100.0 % | 11.7 | 100.0 % | 15912 (3 never) |
| 100 | Q-learning 1.0 | 40,000 | 20/20 | 20/20 | 0.00 | 100.0 % | 12.0 | 100.0 % | 1856 (0 never) |
| 100 | SARSA 0.2 | 40,000 | 0/20 | 0/20 | 4.86 | 100.0 % | 10.1 | 100.0 % | never (20 never) |
| 100 | DQN | 40,000 | 5/5 | 5/5 | 0.00 | 100.0 % | 12.0 | 100.0 % | 5432 (0 never) |
| 100 | A2C | 40,000 | 0/5 | 0/5 | 4.50 | 100.0 % | 10.0 | 98.8 % | never (5 never) |
| 100 | PPO | 40,000 | 5/5 | 5/5 | 0.00 | 100.0 % | 12.0 | 99.8 % | 18552 (0 never) |

Learners: the same number of moves each; tabular ones 20 seeds, networks 5 seeds. Mean moves is over the policies that reach the goal (for the random player: expected length of a game, a lost one counting as the full limit). The random player's gap and win chance are exact, not simulated.

## learning_rate

| Algorithm | Rate | Solved after 3,000 moves | Solved after 10,000 moves | Solved after 30,000 moves | Near after 30,000 | Mean gap | Wins | Perfect player wins |
|---|---|---|---|---|---|---|---|---|
| Q-learning | 0.1 | 36.5 % | 57.5 % | 73.5 % | 77.5 % | 1.56 | 99.0 % | 97.0 % |
| Q-learning | 0.2 | 38.0 % | 73.0 % | 86.5 % | 87.5 % | 0.78 | 98.0 % | 97.0 % |
| Q-learning | 0.5 | 41.5 % | 96.5 % | 98.5 % | 99.0 % | 0.16 | 97.5 % | 97.0 % |
| Q-learning | 1.0 | 91.0 % | 100.0 % | 100.0 % | 100.0 % | 0.00 | 97.0 % | 97.0 % |
| SARSA | 0.1 | 22.5 % | 51.5 % | 61.0 % | 64.0 % | 2.74 | 100.0 % | 97.0 % |
| SARSA | 0.2 | 22.5 % | 58.5 % | 58.5 % | 62.0 % | 2.99 | 100.0 % | 97.0 % |
| SARSA | 0.5 | 18.5 % | 17.0 % | 17.0 % | 18.5 % | 10.85 | 100.0 % | 97.0 % |
| SARSA | 1.0 | 2.0 % | 0.0 % | 0.0 % | 0.0 % | 48.62 | 97.5 % | 97.0 % |

200 held-out random boards of 100 squares (8 snakes, 8 ladders), none dropped. One training run per board and setting; epsilon falls over the first 60 % of the longest budget, so the earlier columns are looks at a run that still explores. On some boards the perfect player for this reward circles and never wins (see the loops table). There "solved" means having learned to circle, and the last column is what the wins of a solved learner are.

## learning_rate_sizes

| Squares | Rate | Boards | Solved exactly | Near | Mean gap | Wins | Perfect player wins |
|---|---|---|---|---|---|---|---|
| 50 | 0.2 | 200 | 98.0 % | 99.5 % | 0.02 | 100.0 % | 100.0 % |
| 50 | 1.0 | 200 | 100.0 % | 100.0 % | 0.00 | 100.0 % | 100.0 % |
| 100 | 0.2 | 200 | 86.5 % | 87.5 % | 0.78 | 98.0 % | 97.0 % |
| 100 | 1.0 | 200 | 100.0 % | 100.0 % | 0.00 | 97.0 % | 97.0 % |
| 200 | 0.2 | 200 | 52.0 % | 55.5 % | 3.25 | 88.5 % | 82.5 % |
| 200 | 1.0 | 200 | 99.0 % | 99.5 % | 0.07 | 83.0 % | 82.5 % |

Q-learning after 30,000 moves.

## learning_rate_dice

| Rate | 3,000 moves | 10,000 moves | 30,000 moves | 100,000 moves | 300,000 moves | Worst board at 300,000 |
|---|---|---|---|---|---|---|
| 0.1 | 86.1 % | 93.0 % | 95.0 % | 98.4 % | 98.4 % | 93.4 % |
| 0.2 | 87.1 % | 90.9 % | 95.4 % | 97.1 % | 96.8 % | 87.7 % |
| 0.5 | 82.8 % | 87.7 % | 91.5 % | 90.6 % | 93.6 % | 83.8 % |
| 1.0 | 43.0 % | 62.8 % | 63.6 % | 62.4 % | 71.4 % | 44.6 % |

Random dice with the choice to pass, 50 held-out boards of 50 squares: the exact value of the learned policy as a share of the exact optimum (mean over boards). The smallest optimum is 50.8.

## board_change

| Rate | Starts from | Right after the change | After 300 episodes |
|---|---|---|---|
| 0.2 | old table | 8 % | 88 % |
| 0.2 | empty table | -7 % | 95 % |
| 1.0 | old table | -36 % | 99 % |
| 1.0 | empty table | -7 % | 100 % |

30 pairs of 50-square boards, the notebook's setting. Return as a share of the optimum. The boards come from `safe_board`, which drops boards on which the perfect player circles.

## loops

| Points per ladder | gamma 0.9 | gamma 0.95 | gamma 0.99 |
|---|---|---|---|
| 0 | 0 (0.0 %) | 0 (0.0 %) | 0 (0.0 %) |
| 5 | 0 (0.0 %) | 0 (0.0 %) | 0 (0.0 %) |
| 10 | 0 (0.0 %) | 0 (0.0 %) | 0 (0.0 %) |
| 15 | 0 (0.0 %) | 0 (0.0 %) | 58 (5.8 %) |
| 20 | 0 (0.0 %) | 44 (4.4 %) | 61 (6.1 %) |
| 25 | 13 (1.3 %) | 56 (5.6 %) | 731 (73.1 %) |
| 30 | 40 (4.0 %) | 86 (8.6 %) | 867 (86.7 %) |
| 35 | 55 (5.5 %) | 420 (42.0 %) | 873 (87.3 %) |
| 40 | 114 (11.4 %) | 647 (64.7 %) | 877 (87.7 %) |
| step cost | 0 (0.0 %) | 0 (0.0 %) | 0 (0.0 %) |

Boards (of 1000 random boards of 100 squares, 8 snakes and 8 ladders) on which the perfect player for that reward never reaches the goal. Every such case was confirmed by playing 5,000 moves. Ties (a finishing and a circling route worth the same to within 1e-6, among single-die changes): 0; the closest call that is not a tie: 0.005050 points of value.

Why the step cost cannot loop: every move that does not reach the goal costs 1, so circling for ever is worth -1 / (1 - gamma). A route that reaches the goal in k moves is worth 100 gamma^(k-1) - (1 - gamma^(k-1)) / (1 - gamma), which is larger for every k. So from any square that can reach the goal, the perfect player finishes.

## loops_agents

| Q-learning (rate 1.0) trained with | Boards | Runs | Finishes | Wins | Extra moves when it wins | Boards where no run wins |
|---|---|---|---|---|---|---|
| course rewards | 44 | 220 | 0.0 % | 0.0 % | - | 44 |
| step cost | 44 | 220 | 100.0 % | 100.0 % | 0.0 | 0 |

On the boards where the perfect player circles (20 points per ladder, gamma 0.95). A player who also sees the moves left (`clock_optimum`) wins on 44 of 44 of these boards and needs on average 39.3 moves more than the fewest possible (largest: 42).

## loops_circles

| Board | Circle of the perfect player | Points per lap | Value of circling | Value of the best route without snakes | Its moves |
|---|---|---|---|---|---|
| Trap | 9 -> 16 -> 2 | 20 | 146.89 | 142.79 | 4 |
| random board 300028 | 87 -> 95 -> 77 | 20 | 170.04 | 157.72 | 10 |

## rewards

| Board | Reward design | Rate | Wins | Moves when it wins | Ends on a shortest route | Moves until shortest, median | Moves until within 3 of shortest, median | Exact optimum of the design |
|---|---|---|---|---|---|---|---|---|
| Board 100 | Initial | 0.2 | 100 % | 11.7 | 0 % | never | 776 | finishes |
| Board 100 | Initial | 1.0 | 100 % | 12.0 | 0 % | never | 1,720 | finishes |
| Board 100 | Step cost | 0.2 | 100 % | 9.2 | 77 % | 8,776 | 3,536 | finishes |
| Board 100 | Step cost | 1.0 | 100 % | 9.0 | 100 % | 2,816 | 1,012 | finishes |
| Board 100 | Sparse | 0.2 | 100 % | 9.3 | 73 % | 6,736 | 1,136 | finishes |
| Board 100 | Sparse | 1.0 | 100 % | 9.0 | 100 % | 3,536 | 1,048 | finishes |
| Board 100 | Potential shaping | 0.2 | 100 % | 9.0 | 100 % | 10,216 | 424 | finishes |
| Board 100 | Potential shaping | 1.0 | 100 % | 9.0 | 100 % | 2,608 | 664 | finishes |
| Board 100 | Naive progress | 0.2 | 0 % | - | 0 % | never | never | circles |
| Board 100 | Naive progress | 1.0 | 0 % | - | 0 % | never | never | circles |
| Trap | Initial | 0.2 | 0 % | - | 0 % | never | never | circles |
| Trap | Initial | 1.0 | 0 % | - | 0 % | never | never | circles |
| Trap | Step cost | 0.2 | 100 % | 4.0 | 100 % | 344 | 116 | finishes |
| Trap | Step cost | 1.0 | 100 % | 4.0 | 100 % | 196 | 96 | finishes |
| Trap | Sparse | 0.2 | 100 % | 4.0 | 100 % | 376 | 96 | finishes |
| Trap | Sparse | 1.0 | 100 % | 4.0 | 100 % | 200 | 96 | finishes |
| Trap | Potential shaping | 0.2 | 100 % | 4.0 | 100 % | 388 | 96 | finishes |
| Trap | Potential shaping | 1.0 | 100 % | 4.0 | 100 % | 188 | 96 | finishes |
| Trap | Naive progress | 0.2 | 0 % | - | 0 % | never | never | circles |
| Trap | Naive progress | 1.0 | 0 % | - | 0 % | never | never | circles |

Q-learning, 30 seeds. All designs are judged by moves to the goal, not by their own points. "never": fewer than half of the seeds settle on a shortest route.

## unseen

| Player | Seeds | Share of the optimal return | Mean gap | Wins | Moves | Boards better / worse than furthest | Difference to furthest, points [95 % interval] |
|---|---|---|---|---|---|---|---|
| Random | 1 | 9.0 % | 115.62 | 80.0 % | 18.39 | 0 / 200 | - |
| Furthest | 1 | 96.8 % | 4.11 | 100.0 % | 6.01 | 0 / 0 | - |
| Planner, view 6 | 1 | 82.5 % | 22.55 | 100.0 % | 10.12 | 21 / 160 | -14.3 [-16.4, -12.1] |
| Planner, view 12 | 1 | 95.8 % | 5.39 | 100.0 % | 6.82 | 32 / 56 | -1.0 [-2.3, +0.2] |
| Planner, view 24 | 1 | 99.9 % | 0.18 | 100.0 % | 6.04 | 51 / 5 | +3.0 [+2.2, +3.9] |
| Table, one board | 3 | -46.3 % (-47.1 % to -45.4 %) | 231.84 | 24.7 % | 21.63 | 0 / 200 | -143.1 [-153.5, -132.7] |
| Table, changing boards | 3 | -4.5 % (-11.0 % to -1.1 %) | 159.55 | 57.5 % | 16.96 | 0 / 198 | -101.3 [-107.4, -95.3] |
| DQN, view 12 | 3 | 97.0 % (96.3 % to 97.6 %) | 3.87 | 99.8 % | 6.53 | 37 / 62 | +0.2 [-0.7, +1.0] |
| A2C, view 12 | 3 | 97.5 % (97.4 % to 97.6 %) | 3.19 | 100.0 % | 6.24 | 24 / 36 | +0.7 [+0.1, +1.4] |
| PPO, view 12 | 3 | 97.7 % (97.4 % to 97.8 %) | 3.03 | 100.0 % | 6.20 | 24 / 31 | +0.8 [+0.2, +1.5] |
| PPO, view 6 | 3 | 97.7 % (97.6 % to 97.8 %) | 2.92 | 100.0 % | 6.13 | 20 / 18 | +0.9 [+0.3, +1.5] |
| PPO, view 24 | 3 | 97.1 % (96.9 % to 97.2 %) | 3.80 | 100.0 % | 6.27 | 22 / 40 | +0.2 [-0.4, +0.9] |
| Perfect player | 1 | 100.0 % | 0.00 | 100.0 % | 6.01 | 53 / 0 | - |

Trained on 500 boards, tested on 200 boards seen by nobody during training, 50 squares, 5 snakes and 5 ladders. Both sets are the notebook's: `safe_board` drops boards on which the perfect player circles (0 dropped among the training draws, 0 among the test draws). Share of the optimal return is the mean discounted return within the move limit divided by the mean of the perfect player's, as in the notebook; the gap has no move limit. `furthest` looks 6 squares ahead and learns nothing. The difference to it is paired by board (mean over seeds), in points of the optimal return; the interval is a bootstrap over boards, so it covers the choice of boards, not the luck of training.

## duel_solution

| Board | First player, perfect play | Plies | Positions won | lost | drawn | Reachable from the start |
|---|---|---|---|---|---|---|
| 30 | wins | 5 | 602 | 239 | 0 | 484 |
| 50 | draw | - | 1,462 | 867 | 72 | 1,442 |
| 100 | draw | - | 5,629 | 4,139 | 33 | 6,717 |

The race without a move limit, solved by retrograde analysis. The perfect player wins as fast as it can, else keeps the draw, else loses as slowly as it can. It never loses a game it can avoid losing, but it does not try to exploit a weak player, so it can win less often against the rule than a specialist does.

## duel

| Board | Player | Against | Moving first: win / nobody / loss | Moving second: win / nobody / loss |
|---|---|---|---|---|
| 30 | Random | rule | 3.8 % / 0.0 % / 96.2 % | 1.6 % / 0.0 % / 98.4 % |
| 30 | Random | perfect | 1.7 % / 0.0 % / 98.3 % | 0.0 % / 0.0 % / 100.0 % |
| 30 | Rule, no noise | rule | 97.5 % / 1.0 % / 1.5 % | 25.9 % / 5.8 % / 68.3 % |
| 30 | Rule, no noise | perfect | 83.3 % / 0.0 % / 16.7 % | 0.0 % / 0.0 % / 100.0 % |
| 30 | Fastest solo route | rule | 100.0 % / 0.0 % / 0.0 % | 42.1 % / -0.0 % / 57.9 % |
| 30 | Fastest solo route | perfect | 100.0 % / 0.0 % / 0.0 % | 0.0 % / 0.0 % / 100.0 % |
| 30 | Q vs rule | rule | 99.9 % / 0.0 % / 0.1 % | 94.7 % / 0.0 % / 5.3 % |
| 30 | Q vs rule | perfect | 79.5 % / 0.0 % / 20.5 % | 0.0 % / 0.0 % / 100.0 % |
| 30 | Self-play, rate 1.0 | rule | 100.0 % / 0.0 % / 0.0 % | 28.6 % / 0.0 % / 71.4 % |
| 30 | Self-play, rate 1.0 | perfect | 100.0 % / 0.0 % / 0.0 % | 0.0 % / 0.0 % / 100.0 % |
| 30 | Self-play, rate 0.1 | rule | 100.0 % / 0.0 % / 0.0 % | 28.8 % / 0.0 % / 71.2 % |
| 30 | Self-play, rate 0.1 | perfect | 100.0 % / 0.0 % / 0.0 % | 0.0 % / 0.0 % / 100.0 % |
| 30 | Perfect player | rule | 100.0 % / 0.0 % / 0.0 % | 40.5 % / 0.0 % / 59.5 % |
| 30 | Perfect player | perfect | 100.0 % / 0.0 % / 0.0 % | 0.0 % / 0.0 % / 100.0 % |
| 50 | Random | rule | 0.7 % / 0.0 % / 99.3 % | 0.7 % / 0.0 % / 99.3 % |
| 50 | Random | perfect | 0.0 % / 0.0 % / 100.0 % | 0.0 % / 0.0 % / 100.0 % |
| 50 | Rule, no noise | rule | 37.0 % / 0.1 % / 62.9 % | 93.8 % / 1.5 % / 4.7 % |
| 50 | Rule, no noise | perfect | 0.0 % / 16.7 % / 83.3 % | 0.0 % / 57.4 % / 42.6 % |
| 50 | Fastest solo route | rule | 97.8 % / 2.2 % / 0.0 % | 88.5 % / 2.2 % / 9.4 % |
| 50 | Fastest solo route | perfect | 0.0 % / 100.0 % / 0.0 % | 0.0 % / 100.0 % / 0.0 % |
| 50 | Q vs rule | rule | 99.6 % / 0.0 % / 0.4 % | 99.7 % / 0.1 % / 0.2 % |
| 50 | Q vs rule | perfect | 0.0 % / 0.0 % / 100.0 % | 0.0 % / 16.7 % / 83.3 % |
| 50 | Self-play, rate 1.0 | rule | 94.7 % / 5.3 % / 0.0 % | 99.7 % / 0.3 % / 0.0 % |
| 50 | Self-play, rate 1.0 | perfect | 0.0 % / 100.0 % / 0.0 % | 0.0 % / 100.0 % / 0.0 % |
| 50 | Self-play, rate 0.1 | rule | 94.7 % / 5.3 % / 0.0 % | 99.7 % / 0.3 % / 0.0 % |
| 50 | Self-play, rate 0.1 | perfect | 0.0 % / 100.0 % / 0.0 % | 0.0 % / 100.0 % / 0.0 % |
| 50 | Perfect player | rule | 98.3 % / 1.7 % / 0.0 % | 99.4 % / 0.6 % / 0.0 % |
| 50 | Perfect player | perfect | 0.0 % / 100.0 % / 0.0 % | 0.0 % / 100.0 % / 0.0 % |
| 100 | Random | rule | 0.2 % / 0.0 % / 99.8 % | 0.1 % / 0.0 % / 99.9 % |
| 100 | Random | perfect | 0.0 % / 0.0 % / 100.0 % | 0.0 % / 0.0 % / 100.0 % |
| 100 | Rule, no noise | rule | 79.0 % / 1.1 % / 19.9 % | 77.4 % / 1.4 % / 21.1 % |
| 100 | Rule, no noise | perfect | 0.0 % / 100.0 % / 0.0 % | 0.0 % / 86.4 % / 13.6 % |
| 100 | Fastest solo route | rule | 100.0 % / 0.0 % / 0.0 % | 99.6 % / 0.0 % / 0.4 % |
| 100 | Fastest solo route | perfect | 0.0 % / 100.0 % / 0.0 % | 0.0 % / 100.0 % / 0.0 % |
| 100 | Q vs rule | rule | 95.5 % / 0.0 % / 4.5 % | 95.7 % / 0.0 % / 4.3 % |
| 100 | Q vs rule | perfect | 0.0 % / 0.0 % / 100.0 % | 0.0 % / 0.0 % / 100.0 % |
| 100 | Self-play, rate 1.0 | rule | 99.4 % / 0.6 % / 0.0 % | 99.9 % / 0.1 % / 0.0 % |
| 100 | Self-play, rate 1.0 | perfect | 0.0 % / 100.0 % / 0.0 % | 0.0 % / 100.0 % / 0.0 % |
| 100 | Self-play, rate 0.1 | rule | 99.4 % / 0.6 % / 0.0 % | 99.9 % / 0.1 % / 0.0 % |
| 100 | Self-play, rate 0.1 | perfect | 0.0 % / 100.0 % / 0.0 % | 0.0 % / 100.0 % / 0.0 % |
| 100 | Perfect player | rule | 99.9 % / 0.1 % / 0.0 % | 100.0 % / 0.0 % / 0.0 % |
| 100 | Perfect player | perfect | 0.0 % / 100.0 % / 0.0 % | 0.0 % / 100.0 % / 0.0 % |

Exact chances, with n // 2 moves each. "rule": wins if it can, else captures, else moves to the highest square, with 20 % random moves. Learned players: mean of 10 seeds.

## duel_keeps

| Board | Player | Keeps the solved result, reachable positions | reachable ones where the die matters | all positions | Reachable positions where the die matters |
|---|---|---|---|---|---|
| 30 | Random | 66.0 % | 43.3 % | 67.1 % | 290 of 484 |
| 30 | Rule, no noise | 92.6 % | 87.6 % | 90.7 % | 290 of 484 |
| 30 | Fastest solo route | 90.7 % | 84.5 % | 89.9 % | 290 of 484 |
| 30 | Q vs rule | 88.4 % | 80.7 % | 78.1 % | 290 of 484 |
| 30 | Self-play, rate 1.0 | 100.0 % | 100.0 % | 84.8 % | 290 of 484 |
| 30 | Self-play, rate 0.1 | 100.0 % | 100.0 % | 84.8 % | 290 of 484 |
| 30 | Perfect player | 100.0 % | 100.0 % | 100.0 % | 290 of 484 |
| 50 | Random | 76.9 % | 40.8 % | 78.2 % | 563 of 1,442 |
| 50 | Rule, no noise | 92.9 % | 81.9 % | 92.5 % | 563 of 1,442 |
| 50 | Fastest solo route | 83.6 % | 57.9 % | 84.8 % | 563 of 1,442 |
| 50 | Q vs rule | 84.3 % | 59.8 % | 81.5 % | 563 of 1,442 |
| 50 | Self-play, rate 1.0 | 100.0 % | 100.0 % | 91.0 % | 563 of 1,442 |
| 50 | Self-play, rate 0.1 | 100.0 % | 100.0 % | 91.0 % | 563 of 1,442 |
| 50 | Perfect player | 100.0 % | 100.0 % | 100.0 % | 563 of 1,442 |
| 100 | Random | 88.1 % | 45.3 % | 88.3 % | 1,462 of 6,717 |
| 100 | Rule, no noise | 98.7 % | 94.3 % | 98.8 % | 1,462 of 6,717 |
| 100 | Fastest solo route | 94.3 % | 74.0 % | 94.6 % | 1,462 of 6,717 |
| 100 | Q vs rule | 89.8 % | 53.2 % | 88.9 % | 1,462 of 6,717 |
| 100 | Self-play, rate 1.0 | 97.3 % | 87.6 % | 94.0 % | 1,462 of 6,717 |
| 100 | Self-play, rate 0.1 | 97.3 % | 87.6 % | 94.0 % | 1,462 of 6,717 |
| 100 | Perfect player | 100.0 % | 100.0 % | 100.0 % | 1,462 of 6,717 |

"Keeps" means the chosen die does not turn a won position into a drawn or lost one, or a drawn one into a lost one (race without a move limit). "All positions" also counts positions no game can reach (a piece on a ladder foot or a snake head), which no learner ever visits.

## noise

| Board | Learner | Value without noise | Optimum without noise | Value with 40 % random dice | Optimum with noise |
|---|---|---|---|---|---|
| 30 | Q-learning 0.1 | 129.2 | 129.2 | 106.1 | 106.7 |
| 30 | Q-learning 1.0 | 129.2 | 129.2 | 106.4 | 106.7 |
| 30 | SARSA 0.1 | 129.2 | 129.2 | 106.4 | 106.7 |
| 50 | Q-learning 0.1 | 130.8 | 130.8 | 103.7 | 105.8 |
| 50 | Q-learning 1.0 | 130.8 | 130.8 | 104.5 | 105.8 |
| 50 | SARSA 0.1 | 130.8 | 130.8 | 105.2 | 105.8 |
| 100 | Q-learning 0.1 | 126.5 | 127.3 | 89.2 | 94.4 |
| 100 | Q-learning 1.0 | 127.3 | 127.3 | 88.9 | 94.4 |
| 100 | SARSA 0.1 | 120.9 | 127.3 | 92.0 | 94.4 |

Trained for ever with 40 % random dice from random squares, 10 seeds; exact values from square 1. Squares on which Q-learning 0.1 and SARSA 0.1 choose a different die (mean): board 30: 11; board 50: 16; board 100: 41.

## random_dice

| Board | Variant | Policy | Seeds | Value of square 1 | Wins | Moves | Snakes accepted to save the shield |
|---|---|---|---|---|---|---|---|
| 30 | move only | No decision | 1 | 26.81 | 65.1 % | 11.6 | - |
| 30 | may pass | Never pass | 1 | 26.81 | 65.1 % | 11.6 | - |
| 30 | may pass | Pass when a snake is rolled | 1 | 46.38 | 79.7 % | 10.6 | - |
| 30 | may pass | Q-learning | 10 | 67.87 | 65.2 % | 11.7 | - |
| 30 | may pass | Exact optimum | 1 | 68.67 | 57.2 % | 12.4 | - |
| 30 | one shield | Shield never used | 1 | 26.81 | 65.1 % | 11.6 | - |
| 30 | one shield | Shield on the first snake | 1 | 40.92 | 77.3 % | 10.6 | - |
| 30 | one shield | Q-learning | 10 | 40.92 | 77.3 % | 10.6 | none |
| 30 | one shield | Exact optimum | 1 | 40.92 | 77.3 % | 10.6 | none |
| 50 | move only | No decision | 1 | 23.16 | 87.8 % | 17.1 | - |
| 50 | may pass | Never pass | 1 | 23.16 | 87.8 % | 17.1 | - |
| 50 | may pass | Pass when a snake is rolled | 1 | 43.72 | 91.4 % | 16.3 | - |
| 50 | may pass | Q-learning | 10 | 62.73 | 81.2 % | 18.0 | - |
| 50 | may pass | Exact optimum | 1 | 62.99 | 80.6 % | 17.9 | - |
| 50 | one shield | Shield never used | 1 | 23.16 | 87.8 % | 17.1 | - |
| 50 | one shield | Shield on the first snake | 1 | 34.41 | 91.0 % | 16.1 | - |
| 50 | one shield | Q-learning | 10 | 34.46 | 91.3 % | 16.1 | 16 |
| 50 | one shield | Exact optimum | 1 | 34.55 | 91.3 % | 16.0 | 16 |
| 100 | move only | No decision | 1 | -2.44 | 82.6 % | 35.4 | - |
| 100 | may pass | Never pass | 1 | -2.44 | 82.6 % | 35.4 | - |
| 100 | may pass | Pass when a snake is rolled | 1 | 25.21 | 99.1 % | 28.3 | - |
| 100 | may pass | Q-learning | 10 | 42.45 | 97.7 % | 29.7 | - |
| 100 | may pass | Exact optimum | 1 | 42.92 | 97.7 % | 29.9 | - |
| 100 | one shield | Shield never used | 1 | -2.44 | 82.6 % | 35.4 | - |
| 100 | one shield | Shield on the first snake | 1 | 12.31 | 88.6 % | 32.1 | - |
| 100 | one shield | Q-learning | 10 | 12.31 | 88.6 % | 32.1 | none |
| 100 | one shield | Exact optimum | 1 | 12.61 | 90.5 % | 31.6 | 33 52 |

## td

| Board | TD(0), mean | range over seeds | Exact |
|---|---|---|---|
| 30 | 26.4 | 24.7 to 27.7 | 26.8 |
| 50 | 23.8 | 23.0 to 25.1 | 23.2 |
| 100 | -3.4 | -4.1 to -2.8 | -2.4 |

## reproduce

33 of 33 printed notebook numbers are reproduced.

| Quantity | Notebook | Now | Match |
|---|---|---|---|
| board 30: fewest moves (BFS) | 3 | 3 | yes |
| board 30: moves of value iteration | 3 | 3 | yes |
| board 30: reward of value iteration | 140 | 140 | yes |
| board 30: path of value iteration | 1 12 24 30 | 1 12 24 30 | yes |
| board 50: fewest moves (BFS) | 5 | 5 | yes |
| board 50: moves of value iteration | 6 | 6 | yes |
| board 50: reward of value iteration | 158 | 158 | yes |
| board 50: path of value iteration | 1 15 17 27 39 44 50 | 1 15 17 27 39 44 50 | yes |
| board 100: fewest moves (BFS) | 9 | 9 | yes |
| board 100: moves of value iteration | 12 | 12 | yes |
| board 100: reward of value iteration | 194 | 194 | yes |
| board 100: path of value iteration | 1 6 12 25 42 43 54 58 64 70 81 97 100 | 1 6 12 25 42 43 54 58 64 70 81 97 100 | yes |
| demo agent after 5 episodes | 8 moves, 156, 1 2 15 20 27 39 42 45 50 | 8 moves, 156, 1 2 15 20 27 39 42 45 50 | yes |
| demo agent after 10 episodes | 6 moves, 158, 1 15 20 27 39 45 50 | 6 moves, 158, 1 15 20 27 39 45 50 | yes |
| demo agent after 20 episodes | 6 moves, 158, 1 15 18 27 39 45 50 | 6 moves, 158, 1 15 18 27 39 45 50 | yes |
| demo agent after 40 episodes | 6 moves, 158, 1 15 18 27 39 44 50 | 6 moves, 158, 1 15 18 27 39 44 50 | yes |
| demo agent after 1500 episodes | 6 moves, 158, 1 15 20 27 39 44 50 | 6 moves, 158, 1 15 20 27 39 44 50 | yes |
| board 30: expected rolls, random dice | 14.3 | 14.3 | yes |
| board 30: TD(0) value of square 1 | 25.3 | 25.3 | yes |
| board 30: exact value of square 1 | 26.8 | 26.8 | yes |
| board 50: expected rolls, random dice | 17.8 | 17.8 | yes |
| board 50: TD(0) value of square 1 | 23.0 | 23.0 | yes |
| board 50: exact value of square 1 | 23.2 | 23.2 | yes |
| board 100: expected rolls, random dice | 38.0 | 38.0 | yes |
| board 100: TD(0) value of square 1 | -2.8 | -2.8 | yes |
| board 100: exact value of square 1 | -2.4 | -2.4 | yes |
| board change, % of optimum right after the change, old table | 8 | 8 | yes |
| board change, % of optimum right after the change, empty table | -7 | -7 | yes |
| board change, % of optimum after 300 episodes, old table | 88 | 88 | yes |
| board change, % of optimum after 300 episodes, empty table | 95 | 95 | yes |
| trap board: first 13 squares of the learned path | 1 9 16 2 9 16 2 9 16 2 9 16 2 | 1 9 16 2 9 16 2 9 16 2 9 16 2 | yes |
| boards of 400 whose perfect player never finishes | 18 | 18 | yes |
| mean fewest moves on the 200 unseen boards | 5.93 | 5.93 | yes |
