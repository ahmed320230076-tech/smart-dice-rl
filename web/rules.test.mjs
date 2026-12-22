// The JavaScript rules against the Python answers in fixtures.json.
// Run with: node --test web/rules.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { test } from "node:test";

const require = createRequire(import.meta.url);
const R = require("./rules.js");
require("./policies.js");
const POLICIES = globalThis.SmartDicePolicies;
const fixtures = JSON.parse(readFileSync(new URL("./fixtures.json", import.meta.url), "utf8"));
const course = ["30", "50", "100"];
const trap = R.BOARD_DATA.trap;

const close = (got, want, message) => assert.ok(Math.abs(got - want) < 1e-6, `${message}: ${got} != ${want}`);

test("the fixtures use the page's gamma and boards", () => {
  assert.equal(fixtures.gamma, R.GAMMA);
  assert.equal(fixtures.boards.length, 24);
  for (const fixture of fixtures.boards.filter((b) => R.BOARD_DATA[b.key])) {
    const { n, ladders, snakes } = fixture;
    assert.deepEqual(R.BOARD_DATA[fixture.key], { n, ladders, snakes });
  }
});

test("transitions", () => {
  for (const board of fixtures.boards) {
    assert.equal(board.transitions.length, 200);
    for (const [square, die, next, reward, done, event] of board.transitions) {
      assert.deepEqual(R.transition(board, square, die), { square: next, reward, event, done });
    }
  }
});

test("optimal values and routes, course rewards and step cost", () => {
  for (const board of fixtures.boards) {
    for (const [name, rewards] of [["brief", R.BRIEF], ["step_cost", R.STEP_COST]]) {
      const want = board[name];
      const solution = R.valueIteration(board, rewards);
      want.values.forEach((value, i) => close(solution.values[i + 1], value, `${board.key} ${name} V(${i + 1})`));
      const path = R.route(board, solution.policy);
      assert.deepEqual(path.squares, want.squares, `${board.key} ${name} route`);
      assert.equal(path.loopStart, want.loop_start, `${board.key} ${name} loop`);
      const start = R.policyValue(board, solution.policy, rewards);
      close(start.value, want.values[0], `${board.key} ${name} value of the route`);
    }
  }
});

test("shortest routes, and step cost takes them", () => {
  for (const board of fixtures.boards) {
    const distance = R.shortestMoves(board).slice(1).map((d) => (d === Infinity ? null : d));
    assert.deepEqual(distance, board.shortest, board.key);
    assert.equal(board.step_cost.loop_start, null, board.key);
    assert.equal(board.step_cost.squares.length - 1, board.shortest[0], board.key);
  }
});

test("lap detection on the trap board", () => {
  const path = R.route(trap, R.valueIteration(trap).policy);
  assert.deepEqual(path.squares, [1, 9, 16, 2, 9]);
  assert.equal(path.loopStart, 1);
  assert.deepEqual(R.lapSquares(path), [9, 16, 2]);
  assert.deepEqual([0, 1, 3, 4, 7, 31].map((m) => R.lapsDone(path, m)), [0, 0, 0, 1, 2, 10]);
  assert.deepEqual([0, 1, 2, 3, 4, 5, 6, 7].map((m) => R.moveIndex(path, m)), [0, 1, 2, 3, 1, 2, 3, 1]);
  // Walking 40 moves stays on the circle.
  let square = 1;
  for (let m = 0; m < 40; m++) {
    const k = R.moveIndex(path, m);
    assert.equal(square, path.squares[k]);
    square = R.transition(trap, square, path.dice[k]).square;
    assert.equal(square, path.squares[k + 1]);
  }
  assert.equal(R.policyValue(trap, R.valueIteration(trap).policy).moves, null);
});

test("a route that finishes has no laps", () => {
  const board = R.BOARD_DATA["30"];
  const path = R.route(board, R.valueIteration(board).policy);
  assert.equal(path.loopStart, null);
  assert.equal(path.squares.at(-1), 30);
  assert.deepEqual(R.lapSquares(path), []);
  assert.equal(R.lapsDone(path, 100), 0);
});

/* The best score any player can reach within the move limit, by backward induction. */
function bestWithinLimit(board) {
  let value = new Array(board.n + 1).fill(0);
  for (let left = 0; left < R.moveLimit(board); left++) {
    value = value.map((_, square) => {
      if (square < 1 || square >= board.n) return 0;
      return Math.max(...R.DICE.map((die) => {
        const move = R.transition(board, square, die);
        return move.reward + (move.done ? 0 : R.GAMMA * value[move.square]);
      }));
    });
  }
  return value[1];
}

test("on the course boards no game scores more than the perfect player", () => {
  for (const n of course) {
    const board = R.BOARD_DATA[n];
    close(bestWithinLimit(board), R.valueIteration(board).values[1], n);
  }
});

/* Late in a game the hint without a move limit walks past the last chance to finish. */
test("with few moves left the best dice still reach the goal in time", () => {
  const late = [
    { n: "50", dice: [1, 1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1, 1, 1, 3, 1, 1, 2, 6], square: 7, left: 5 },
    { n: "100", dice: [3, ...Array(38).fill(4)], square: 4, left: 11 },
  ];
  for (const { n, dice, square, left } of late) {
    const board = R.BOARD_DATA[n];
    let start = R.newSolo();
    for (const die of dice) start = R.playSolo(board, start, die).game;
    assert.deepEqual([start.square, R.moveLimit(board) - start.moves], [square, left]);
    const finish = (pick) => {
      let game = start;
      while (!game.over) game = R.playSolo(board, game, pick(game)).game;
      return game.won;
    };
    const unlimited = R.valueIteration(board);
    assert.equal(finish((game) => R.bestDice(unlimited, game.square)[0]), false, `${n} without a limit`);
    for (const last of [false, true]) {
      const hint = (game) => R.bestDiceWithin(board, game.square, R.moveLimit(board) - game.moves);
      assert.ok(finish((game) => hint(game).at(last ? -1 : 0)), `${n} with the limit`);
    }
  }
});

test("from the start the move limit does not change the best dice on the route", () => {
  for (const n of course) {
    const board = R.BOARD_DATA[n];
    const solution = R.valueIteration(board);
    const path = R.route(board, solution.policy);
    path.dice.forEach((_, k) => {
      const square = path.squares[k];
      assert.deepEqual(R.bestDiceWithin(board, square, R.moveLimit(board) - k), R.bestDice(solution, square), `${n} ${square}`);
    });
  }
});

test("the best dice with a few moves left equal a plain search", () => {
  const board = R.BOARD_DATA["30"];
  const worth = (square, die, left) => {
    const move = R.transition(board, square, die);
    if (move.done || left === 1) return move.reward;
    return move.reward + R.GAMMA * Math.max(...R.DICE.map((next) => worth(move.square, next, left - 1)));
  };
  for (let left = 1; left <= 4; left++) {
    for (let square = 1; square < board.n; square++) {
      const values = R.DICE.map((die) => worth(square, die, left));
      const best = Math.max(...values);
      const want = R.DICE.filter((die) => values[die - 1] >= best - 1e-9);
      assert.deepEqual(R.bestDiceWithin(board, square, left), want, `square ${square} with ${left} left`);
    }
  }
});

test("duel labels, plies and players", () => {
  const letters = { [R.WIN]: "W", [R.DRAW]: "D", [R.LOSS]: "L" };
  for (const n of course) {
    const board = R.BOARD_DATA[n];
    const want = fixtures.duel[n];
    const solution = R.solveDuel(board);
    const size = board.n ** 2;
    assert.equal(Array.from(solution.label.slice(0, size), (v) => letters[v]).join(""), want.label);
    assert.deepEqual(Array.from(solution.plies.slice(0, size)), want.plies);
    for (let me = 1; me < board.n; me++) {
      for (let other = 1; other < board.n; other++) {
        const state = R.positionIndex(board.n, me, other);
        assert.equal(R.ruleDie(board, me, other), R.storedDie(want.rule, state), `rule ${n} ${me} ${other}`);
        const mask = R.perfectDice(solution, me, other).reduce((m, die) => m | (1 << (die - 1)), 0);
        assert.equal(mask, want.perfect[state], `perfect ${n} ${me} ${other}`);
      }
    }
  }
});

test("the answer with a move limit equals a search that counts the moves", () => {
  const board = R.BOARD_DATA["30"];
  const solution = R.solveDuel(board);
  const limit = 5;
  const memo = new Map();
  function search(me, other, mine, theirs) {
    if (mine === 0) return R.DRAW; // turns alternate, so the other player has none left either
    const key = `${me} ${other} ${mine} ${theirs}`;
    if (!memo.has(key)) {
      memo.set(key, Math.max(...R.DICE.map((die) => after(me, other, die, mine, theirs))));
    }
    return memo.get(key);
  }
  function after(me, other, die, mine, theirs) {
    const move = R.duelMove(board, me, other, die);
    return move.me === board.n ? R.WIN : -search(move.other, move.me, theirs, mine - 1) || R.DRAW;
  }
  for (let me = 1; me < board.n; me++) {
    for (let other = 1; other < board.n; other++) {
      // The player to move has as many moves left as the other one, or one more.
      for (const [mine, theirs] of [[1, 0], [1, 1], [2, 1], [2, 2], [limit, limit - 1], [limit, limit]]) {
        const where = `${me} ${other} with ${mine} and ${theirs} moves`;
        assert.equal(R.outcome(solution, me, other, mine, theirs).result, search(me, other, mine, theirs), where);
        const dice = R.dieOutcomes(board, solution, me, other, mine, theirs);
        assert.deepEqual(dice.map((o) => o.result), R.DICE.map((die) => after(me, other, die, mine, theirs)), where);
      }
    }
  }
});

test("solo: overshoot, the goal and the move limit", () => {
  const board = R.BOARD_DATA["30"];
  let game = R.newSolo();
  for (const die of [2, 6, 6, 3]) game = R.playSolo(board, game, die).game;
  assert.equal(game.square, 27);
  const far = R.playSolo(board, game, 6);
  assert.equal(far.move.event, "invalid");
  assert.equal(far.game.square, 27);
  const done = R.playSolo(board, far.game, 3).game;
  assert.deepEqual([done.square, done.won, done.over, done.moves], [30, true, true, 6]);
  assert.equal(R.playSolo(board, done, 1).move, null);

  let lost = R.newSolo();
  while (!lost.over) lost = R.playSolo(board, lost, lost.square > 24 ? 6 : 1).game;
  assert.deepEqual([lost.moves, lost.won], [15, false]);
});

test("race: who starts, capture, safe squares and running out of moves", () => {
  const board = R.BOARD_DATA["50"];
  let game = R.newRace(1);
  game = R.playRace(board, game, 6).game;
  assert.deepEqual(game.squares, [1, 7]);
  assert.equal(game.turn, 0);
  const capture = R.playRace(board, game, 6);
  assert.ok(capture.move.captured);
  assert.deepEqual(capture.game.squares, [7, 1]);
  // Square 15 is a ladder top (from 3): nobody is sent back from there.
  assert.equal(R.duelMove(board, 9, 15, 6).other, 15);

  let slow = R.newRace(0);
  while (!slow.over) slow = R.playRace(board, slow, slow.squares[slow.turn] > 43 ? 6 : 1).game;
  if (slow.winner === null) assert.deepEqual(slow.moves, [25, 25]);
  assert.equal(R.playRace(board, slow, 1).move, null);
});

test("whole races between the computer players end by the rules", () => {
  for (const n of course) {
    const board = R.BOARD_DATA[n];
    const solution = R.solveDuel(board);
    for (const kind of ["rule", "trained", "selfplay", "perfect"]) {
      const context = { solution, digits: POLICIES[kind]?.[n] };
      const random = R.seededRandom(5);
      for (const first of [0, 1]) {
        let game = R.newRace(first);
        while (!game.over) {
          const me = game.squares[game.turn];
          const other = game.squares[1 - game.turn];
          const die = R.chooseDie(kind, board, me, other, context, random);
          assert.ok(R.DICE.includes(die));
          game = R.playRace(board, game, die).game;
        }
        assert.ok(game.moves.every((m) => m <= R.moveLimit(board)));
      }
    }
  }
});

test("stored policies have one die per state", () => {
  for (const n of course) {
    assert.match(POLICIES.solo[n], new RegExp(`^[0-5]{${n}}$`));
    for (const kind of ["trained", "selfplay"]) {
      assert.match(POLICIES[kind][n], new RegExp(`^[0-5]{${n * n}}$`));
    }
  }
});

test("the trained agent that the page shows reaches the goal", () => {
  for (const n of course) {
    const board = R.BOARD_DATA[n];
    let game = R.newSolo();
    while (!game.over) game = R.playSolo(board, game, R.storedDie(POLICIES.solo[n], game.square - 1)).game;
    assert.ok(game.won, n);
  }
});

test("random boards are solvable, full and the same for the same seed", () => {
  for (let seed = 1; seed <= 50; seed++) {
    const board = R.randomBoard(100, 8, 8, R.seededRandom(seed));
    assert.equal(Object.keys(board.ladders).length, 8);
    assert.equal(Object.keys(board.snakes).length, 8);
    const ends = [board.ladders, board.snakes].flatMap((j) => Object.entries(j).flat().map(Number));
    assert.equal(new Set(ends).size, 32);
    assert.ok(ends.every((e) => e > 1 && e < 100));
    assert.ok(Object.entries(board.ladders).every(([foot, top]) => top > Number(foot)));
    assert.ok(Object.entries(board.snakes).every(([head, tail]) => tail < Number(head)));
    assert.ok(R.shortestMoves(board)[1] < Infinity);
    assert.deepEqual(board, R.randomBoard(100, 8, 8, R.seededRandom(seed)));
  }
});
