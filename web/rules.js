/* Smart dice: the rules, the solvers and the players as pure functions (no DOM).
   A classic script in the browser (global SmartDice), a CommonJS module in node.
   Each function mirrors the Python package; web/fixtures.json checks that they agree. */
(function () {
  "use strict";

  const GAMMA = 0.95;
  const TOL = 1e-10;
  const DICE = [1, 2, 3, 4, 5, 6];
  const WIN = 1;
  const DRAW = 0;
  const LOSS = -1;
  const RULE_NOISE = 0.2;

  /* The boards of board.py, written as plain JSON so that a Python test can compare them. */
  const BOARD_DATA = {
    "30": {
      "n": 30,
      "ladders": {"3": 12, "8": 17, "15": 24},
      "snakes": {"14": 5, "21": 9, "28": 18}
    },
    "50": {
      "n": 50,
      "ladders": {"3": 15, "13": 24, "14": 22, "23": 27, "29": 39},
      "snakes": {"16": 7, "19": 10, "33": 26, "40": 31, "49": 44}
    },
    "100": {
      "n": 100,
      "ladders": {"18": 25, "24": 45, "29": 42, "49": 54, "72": 94, "75": 81, "82": 97, "85": 90},
      "snakes": {"8": 4, "33": 13, "52": 43, "65": 44, "69": 46, "73": 68, "77": 58, "84": 66}
    },
    "trap": {
      "n": 30,
      "ladders": {"3": 9, "10": 16, "20": 26},
      "snakes": {"18": 2, "23": 13, "28": 21}
    }
  };

  /* ---------- the rules ---------- */

  function rewardsFor(ladder) {
    return { goal: 100, ladder: ladder, normal: -1, snake: -20, invalid: -10 };
  }

  const BRIEF = rewardsFor(20);
  const STEP_COST = { goal: 100, ladder: -1, normal: -1, snake: -1, invalid: -10 };

  const moveLimit = (board) => Math.floor(board.n / 2);

  /* The only place that knows how a die moves a piece. Overshooting the goal stays put. */
  function transition(board, square, die, rewards = BRIEF) {
    const target = square + die;
    if (target > board.n) return step(square, rewards.invalid, "invalid");
    if (target === board.n) return step(target, rewards.goal, "goal");
    if (board.ladders[target] !== undefined) {
      return step(board.ladders[target], rewards.ladder, "ladder");
    }
    if (board.snakes[target] !== undefined) {
      return step(board.snakes[target], rewards.snake, "snake");
    }
    return step(target, rewards.normal, "normal");
  }

  function step(square, reward, event) {
    return { square, reward, event, done: event === "goal" };
  }

  /* ---------- solo solvers ---------- */

  /* Optimal values without a move limit. values[square], q[(square - 1) * 6 + die - 1],
     policy[square] = the first best die. */
  function valueIteration(board, rewards = BRIEF, gamma = GAMMA) {
    const moves = moveTable(board, rewards, gamma);
    const size = (board.n - 1) * 6;
    const q = new Float64Array(size);
    let values = new Float64Array(board.n + 1);
    let change = Infinity;
    while (change >= TOL) {
      const next = new Float64Array(board.n + 1);
      change = 0;
      for (let square = 1; square < board.n; square++) {
        const row = (square - 1) * 6;
        let best = -Infinity;
        for (let i = row; i < row + 6; i++) {
          q[i] = moves.reward[i] + moves.discount[i] * values[moves.next[i]];
          if (q[i] > best) best = q[i];
        }
        next[square] = best;
        change = Math.max(change, Math.abs(best - values[square]));
      }
      values = next;
    }
    return { q, values, policy: firstBest(board, q) };
  }

  function moveTable(board, rewards, gamma) {
    const size = (board.n - 1) * 6;
    const table = {
      next: new Int32Array(size),
      reward: new Float64Array(size),
      discount: new Float64Array(size),
    };
    for (let square = 1; square < board.n; square++) {
      for (const die of DICE) {
        const i = (square - 1) * 6 + die - 1;
        const move = transition(board, square, die, rewards);
        table.next[i] = move.square;
        table.reward[i] = move.reward;
        table.discount[i] = move.done ? 0 : gamma;
      }
    }
    return table;
  }

  function firstBest(board, q) {
    const policy = new Array(board.n + 1).fill(1);
    for (let square = 1; square < board.n; square++) {
      const row = (square - 1) * 6;
      for (const die of DICE) {
        if (q[row + die - 1] > q[row + policy[square] - 1]) policy[square] = die;
      }
    }
    return policy;
  }

  /* All dice that are as good as the best one on this square. */
  function bestDice(solution, square) {
    const row = (square - 1) * 6;
    const best = solution.values[square];
    return DICE.filter((die) => solution.q[row + die - 1] >= best - 1e-9);
  }

  /* All best dice on this square when only `left` moves (at least 1) remain: the move limit
     changes the answer late in a game. Backward induction with the game's rewards and gamma. */
  function bestDiceWithin(board, square, left) {
    const moves = moveTable(board, BRIEF, GAMMA);
    const q = new Float64Array((board.n - 1) * 6);
    const values = new Float64Array(board.n + 1);
    for (let k = 0; k < left; k++) {
      for (let i = 0; i < q.length; i++) q[i] = moves.reward[i] + moves.discount[i] * values[moves.next[i]];
      for (let s = 1; s < board.n; s++) values[s] = Math.max(...q.subarray((s - 1) * 6, s * 6));
    }
    return bestDice({ q, values }, square);
  }

  /* Follow a policy (policy[square] = die) from square 1 until the goal or a repeated square.
     squares[k] is the square after k moves; loopStart is null if the goal is reached, else the
     index in squares at which the endless circle begins. */
  function route(board, policy) {
    const squares = [1];
    const dice = [];
    const seen = new Map([[1, 0]]);
    let square = 1;
    for (;;) {
      const die = policy[square];
      const move = transition(board, square, die);
      square = move.square;
      dice.push(die);
      squares.push(square);
      if (move.done) return { squares, dice, loopStart: null };
      if (seen.has(square)) return { squares, dice, loopStart: seen.get(square) };
      seen.set(square, squares.length - 1);
    }
  }

  const lapLength = (path) => path.squares.length - 1 - path.loopStart;

  /* The squares of the circle, in the order they are visited. */
  function lapSquares(path) {
    return path.loopStart === null ? [] : path.squares.slice(path.loopStart, -1);
  }

  function lapsDone(path, moves) {
    if (path.loopStart === null || moves < path.loopStart) return 0;
    return Math.floor((moves - path.loopStart) / lapLength(path));
  }

  /* Index of the move (0-based) that is made after `moves` moves along the route. */
  function moveIndex(path, moves) {
    if (moves < path.dice.length || path.loopStart === null) return moves;
    return path.loopStart + ((moves - path.loopStart) % lapLength(path));
  }

  /* Exact discounted value from square 1 of a policy, with endless circles summed. */
  function policyValue(board, policy, rewards = BRIEF, gamma = GAMMA) {
    const path = route(board, policy);
    const got = path.dice.map((die, k) => transition(board, path.squares[k], die, rewards).reward);
    const sum = (list) => list.reduce((total, r, i) => total + gamma ** i * r, 0);
    if (path.loopStart === null) return { value: sum(got), moves: got.length };
    const head = got.slice(0, path.loopStart);
    const lap = got.slice(path.loopStart);
    const forever = sum(lap) / (1 - gamma ** lap.length);
    return { value: sum(head) + gamma ** head.length * forever, moves: null };
  }

  /* Fewest moves from each square to the goal (Infinity if it cannot be reached). */
  function shortestMoves(board) {
    const distance = new Array(board.n + 1).fill(Infinity);
    distance[board.n] = 0;
    let changed = true;
    while (changed) {
      changed = false;
      for (let square = board.n - 1; square >= 1; square--) {
        for (const die of DICE) {
          const d = 1 + distance[transition(board, square, die).square];
          if (d < distance[square]) {
            distance[square] = d;
            changed = true;
          }
        }
      }
    }
    return distance;
  }

  /* ---------- random boards ---------- */

  /* A small seeded generator (mulberry32), so that a shared link shows the same board. */
  function seededRandom(seed) {
    let state = seed >>> 0;
    return function () {
      state = (state + 0x6d2b79f5) >>> 0;
      let t = Math.imul(state ^ (state >>> 15), 1 | state);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* A random solvable board, built the way board.random_board builds one. */
  function randomBoard(n, snakes, ladders, random) {
    const between = (lo, hi) => lo + Math.floor(random() * (hi - lo + 1));
    for (;;) {
      const free = new Set();
      for (let square = 2; square < n; square++) free.add(square);
      const board = { n, ladders: {}, snakes: {} };
      const kinds = [...Array(ladders).fill("ladders"), ...Array(snakes).fill("snakes")];
      for (let i = kinds.length - 1; i > 0; i--) {
        const j = between(0, i);
        [kinds[i], kinds[j]] = [kinds[j], kinds[i]];
      }
      let placed = 0;
      for (const kind of kinds) {
        for (let attempt = 0; attempt < 200; attempt++) {
          const high = between(2, n - 1);
          const low = high - between(4, Math.max(12, Math.floor(n / 4)));
          if (!free.has(low) || !free.has(high)) continue;
          free.delete(low);
          free.delete(high);
          if (kind === "ladders") board.ladders[low] = high;
          else board.snakes[high] = low;
          placed++;
          break;
        }
      }
      if (placed === kinds.length && shortestMoves(board)[1] < Infinity) return board;
    }
  }

  /* ---------- the race ---------- */

  const isSafe = (board, square) => square === 1 || Object.values(board.ladders).includes(square);

  /* (my square, their square) after my move. */
  function duelMove(board, me, other, die) {
    const move = transition(board, me, die);
    const captured = move.square === other && !isSafe(board, other);
    return { me: move.square, other: captured ? 1 : other, captured, event: move.event };
  }

  const positionIndex = (n, me, other) => (me - 1) * n + other - 1;

  /* Per position the six positions the opponent then faces; `n * n` means the move wins. */
  function successors(board) {
    const n = board.n;
    const out = new Int32Array(n * n * 6).fill(n * n);
    const safe = new Set([1, ...Object.values(board.ladders)]);
    for (let me = 1; me < n; me++) {
      for (const die of DICE) {
        const mine = transition(board, me, die).square;
        if (mine === n) continue;
        for (let other = 1; other < n; other++) {
          const theirs = mine === other && !safe.has(other) ? 1 : other;
          out[positionIndex(n, me, other) * 6 + die - 1] = positionIndex(n, theirs, mine);
        }
      }
    }
    return out;
  }

  /* Retrograde analysis. label: WIN, DRAW or LOSS for the player to move; plies: single moves to
     the end of the game under best play (0 for draws and finished positions). */
  function solveDuel(board) {
    const n = board.n;
    const size = n * n;
    const next = successors(board);
    const label = new Int8Array(size + 1);
    const plies = new Int32Array(size + 1);
    label[size] = LOSS;
    let open = [];
    for (let me = 1; me < n; me++) {
      for (let other = 1; other < n; other++) open.push(positionIndex(n, me, other));
    }
    for (let ply = 1; ; ply++) {
      const found = [];
      const still = [];
      for (const state of open) {
        let wins = false;
        let losses = true;
        for (let i = state * 6; i < state * 6 + 6; i++) {
          if (label[next[i]] === LOSS) wins = true;
          if (label[next[i]] !== WIN) losses = false;
        }
        if (wins) found.push([state, WIN]);
        else if (losses) found.push([state, LOSS]);
        else still.push(state);
      }
      if (found.length === 0) break;
      for (const [state, value] of found) {
        label[state] = value;
        plies[state] = ply;
      }
      open = still;
    }
    return { n, next, label, plies };
  }

  /* What perfect play gives the player to move when both have a limited number of moves left.
     `moves` counts the winner's moves. */
  function outcome(solution, me, other, myLeft, otherLeft) {
    const state = positionIndex(solution.n, me, other);
    const plies = solution.plies[state];
    if (solution.label[state] === WIN && (plies + 1) / 2 <= myLeft) {
      return { result: WIN, moves: (plies + 1) / 2 };
    }
    if (solution.label[state] === LOSS && plies / 2 <= otherLeft) {
      return { result: LOSS, moves: plies / 2 };
    }
    return { result: DRAW, moves: 0 };
  }

  /* The same for each of the six dice. */
  function dieOutcomes(board, solution, me, other, myLeft, otherLeft) {
    return DICE.map((die) => {
      const after = duelMove(board, me, other, die);
      if (after.me === board.n) return { result: WIN, moves: 1 };
      const reply = outcome(solution, after.other, after.me, otherLeft, myLeft - 1);
      const moves = reply.result === LOSS ? reply.moves + 1 : reply.moves;
      return { result: reply.result === DRAW ? DRAW : -reply.result, moves };
    });
  }

  /* ---------- players ---------- */

  /* Win, else capture, else move to the highest square; the first such die. */
  function ruleDie(board, me, other) {
    let best = 1;
    let bestWorth = -1;
    for (const die of DICE) {
      const after = duelMove(board, me, other, die);
      const worth = (after.me === board.n ? 2000 : 0) + (after.captured ? 1000 : 0) + after.me;
      if (worth > bestWorth) {
        best = die;
        bestWorth = worth;
      }
    }
    return best;
  }

  /* The dice of the perfect player: win fast, else keep the draw, else lose slowly. */
  function perfectDice(solution, me, other) {
    const size = solution.n * solution.n;
    const state = positionIndex(solution.n, me, other);
    const rank = DICE.map((die) => {
      const next = solution.next[state * 6 + die - 1];
      return -solution.label[next] * (size + 1 - solution.plies[next]);
    });
    const best = Math.max(...rank);
    return DICE.filter((die) => rank[die - 1] === best);
  }

  const pick = (list, random) => list[Math.floor(random() * list.length)];

  /* A stored policy is one digit (die - 1) per state. */
  const storedDie = (digits, state) => Number(digits[state]) + 1;

  /* The computer's die. kind: "rule", "trained", "selfplay" or "perfect". `context` holds the
     solution for "perfect" and the digit string for the two learned players. */
  function chooseDie(kind, board, me, other, context, random) {
    if (kind === "rule") {
      return random() < RULE_NOISE ? pick(DICE, random) : ruleDie(board, me, other);
    }
    if (kind === "perfect") return pick(perfectDice(context.solution, me, other), random);
    return storedDie(context.digits, positionIndex(board.n, me, other));
  }

  /* ---------- games ---------- */

  function newSolo() {
    return { square: 1, moves: 0, score: 0, over: false, won: false };
  }

  /* One move of the solo game: the new game state and what happened. */
  function playSolo(board, game, die) {
    if (game.over) return { game, move: null };
    const move = transition(board, game.square, die);
    const moves = game.moves + 1;
    const points = GAMMA ** game.moves * move.reward;
    const next = {
      square: move.square,
      moves,
      score: game.score + points,
      won: move.done,
      over: move.done || moves >= moveLimit(board),
    };
    return { game: next, move: { die, from: game.square, points, ...move } };
  }

  /* first: 0 = you, 1 = the other player. */
  function newRace(first) {
    return { squares: [1, 1], moves: [0, 0], turn: first, over: false, winner: null };
  }

  /* One move of the race by the player whose turn it is. Nobody wins once both have used all
     their moves. */
  function playRace(board, game, die) {
    if (game.over) return { game, move: null };
    const who = game.turn;
    const rival = 1 - who;
    const after = duelMove(board, game.squares[who], game.squares[rival], die);
    const squares = [...game.squares];
    const moves = [...game.moves];
    squares[who] = after.me;
    squares[rival] = after.other;
    moves[who] += 1;
    const won = after.me === board.n;
    const next = {
      squares,
      moves,
      turn: rival,
      winner: won ? who : null,
      over: won || moves[rival] >= moveLimit(board),
    };
    const move = { die, who, from: game.squares[who], to: after.me, ...after };
    return { game: next, move };
  }

  const api = {
    GAMMA, DICE, WIN, DRAW, LOSS, BOARD_DATA, BRIEF, STEP_COST,
    rewardsFor, moveLimit, transition, valueIteration, bestDice, bestDiceWithin, route, lapSquares, lapsDone,
    moveIndex, policyValue, shortestMoves, seededRandom, randomBoard, duelMove, positionIndex,
    successors, solveDuel, outcome, dieOutcomes, ruleDie, perfectDice, storedDie, chooseDie,
    newSolo, playSolo, newRace, playRace,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else globalThis.SmartDice = api;
})();
