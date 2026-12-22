/* Smart dice: state and drawing. The rules, solvers and players are in rules.js.

   The address may end in a hash that sets up the page, for sharing a link, for example
   index.html#mode=rewards&board=trap&bonus=20&walk=11
     mode      solo, race or rewards
     board     30, 50 or 100; in rewards also trap or random
     seed      which random board
     bonus     points per ladder, 0 to 40        gamma     0.9, 0.95 or 0.99
     opponent  rule, trained, selfplay, perfect  start     you or them
     answer    1 shows the answer                best      1 marks the best die
     moves     dice to play at once, such as 6,3,4 (solo and race)
     rng       seed for the other player's dice, so that a race can be replayed
     walk      number of moves to walk along the perfect player's route */
(function () {
  "use strict";

  const R = globalThis.SmartDice;
  const POLICIES = globalThis.SmartDicePolicies;
  const SVG = "http://www.w3.org/2000/svg";
  const HOP = 320;
  const PIPS = {
    1: [[24, 24]],
    2: [[14, 14], [34, 34]],
    3: [[14, 14], [24, 24], [34, 34]],
    4: [[14, 14], [34, 14], [14, 34], [34, 34]],
    5: [[14, 14], [34, 14], [24, 24], [14, 34], [34, 34]],
    6: [[14, 13], [34, 13], [14, 24], [34, 24], [14, 35], [34, 35]],
  };
  const INTRO = {
    solo: "Reach the last square. You pick the number on the die for every move.",
    race: "First to the last square wins. Landing on the other player sends them back to square 1, except on 1 and on ladder tops.",
    rewards: "The perfect player collects as many points as it can. Change what earns points and see where it goes.",
  };
  const OPPONENT_NOTE = {
    rule: "Wins if it can, else captures, else goes as far as it can. One move in five is random.",
    trained: "A table learned by playing the rule-based player.",
    selfplay: "A table learned by playing against itself.",
    perfect: "Uses the solved game: wins whenever a win can be forced, and never throws a draw away.",
  };
  const RULES_LINE = {
    solo: "Goal +100, ladder +20, snake -20, other moves -1, too far -10 and you stay. Points lose 5 % of their value with every move, so there is a best possible score.",
    race: "Each player has as many moves as half the number of squares. After that, nobody wins.",
    rewards: "Goal +100, snake -20, other moves -1. This mode has no move limit.",
  };
  const BOARD_NAMES = {
    30: "30 squares",
    50: "50 squares",
    100: "100 squares",
    trap: "Trap (30 squares)",
    random: "Random (100 squares)",
  };

  const $ = (id) => document.getElementById(id);
  const stillMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  const settings = {
    mode: "solo",
    boardKey: { solo: "50", race: "30", rewards: "trap" },
    seed: 1,
    bonus: 20,
    gamma: 0.95,
    opponent: "rule",
    starter: 0,
    answers: false,
  };
  let board = null;
  let game = null;
  let path = null; // rewards: the perfect player's route
  let run = 0; // grows with every new game, so that old animations stop
  let busy = false;
  let walking = false;
  let watching = false;
  let showBest = false;
  let instant = false; // true while a hash is replayed
  let random = Math.random;
  const solved = new Map();

  /* ---------- small helpers ---------- */

  function remember(key, make) {
    if (!solved.has(key)) solved.set(key, make());
    return solved.get(key);
  }

  const boardKey = () => settings.boardKey[settings.mode];
  const soloSolution = () => remember(`solo ${boardKey()}`, () => R.valueIteration(board));
  const duelSolution = () => remember(`duel ${boardKey()}`, () => R.solveDuel(board));
  const count = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
  const hintDice = () => R.bestDiceWithin(board, game.square, R.moveLimit(board) - game.moves);

  /* No waiting and no gliding, for a replayed hash. */
  function setInstant(on) {
    instant = on;
    $("board").classList.toggle("instant", on);
  }

  function wait(ms) {
    return instant ? Promise.resolve() : new Promise((done) => setTimeout(done, ms));
  }

  function say(text) {
    $("say").textContent = text;
  }

  /* Add a sentence, so that a screen reader reads only the new one. */
  function sayMore(text) {
    $("say").append(` ${text}`);
  }

  function el(name, attributes, parent) {
    const node = document.createElementNS(SVG, name);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    if (parent) parent.appendChild(node);
    return node;
  }

  /* ---------- the board ---------- */

  const columns = () => (board.n === 30 ? 6 : 10);
  const rows = () => Math.ceil(board.n / columns());
  /* The 50-square board has only five rows: taller squares keep its ladders apart. */
  const tall = () => (board.n === 50 ? 140 : 100);

  function corner(square) {
    const cols = columns();
    const row = Math.floor((square - 1) / cols);
    const col = (square - 1) % cols;
    return { x: 100 * (row % 2 ? cols - 1 - col : col), y: tall() * (rows() - 1 - row) };
  }

  function center(square) {
    const { x, y } = corner(square);
    return { x: x + 50, y: y + tall() / 2 };
  }

  function drawBoard() {
    const svg = $("board");
    svg.replaceChildren();
    svg.setAttribute("viewBox", `-3 -3 ${columns() * 100 + 6} ${rows() * tall() + 6}`);
    svg.classList.toggle("narrow", columns() === 6);
    const marker = el("marker", { id: "tip", viewBox: "0 0 10 10", refX: 7, refY: 5, markerWidth: 26, markerHeight: 26, markerUnits: "userSpaceOnUse", orient: "auto" }, el("defs", {}, svg));
    el("path", { d: "M0 0 10 5 0 10Z", class: "arrow" }, marker);
    drawCells(el("g", {}, svg));
    el("g", { id: "last" }, svg);
    el("g", { id: "used" }, svg);
    const jumps = el("g", {}, svg);
    for (const [foot, top] of Object.entries(board.ladders)) drawLadder(jumps, +foot, top);
    for (const [head, tail] of Object.entries(board.snakes)) drawSnake(jumps, +head, tail);
    el("g", { id: "route" }, svg);
    drawNumbers(el("g", {}, svg));
    el("g", { id: "pawns" }, svg);
    drawPawns();
  }

  function drawCells(layer) {
    for (let square = 1; square <= board.n; square++) {
      const { x, y } = corner(square);
      const tint = square === board.n ? "goal" : (x / 100 + y / tall()) % 2 ? "alt" : "";
      el("rect", { x, y, width: 100, height: tall(), class: `cell ${tint}` }, layer);
    }
  }

  function drawNumbers(layer) {
    for (let square = 1; square <= board.n; square++) {
      const { x, y } = corner(square);
      el("text", { x: x + 7, y: y + 29, class: "num" }, layer).textContent = square;
    }
    for (const [square, word] of [[1, "Start"], [board.n, "Goal"]]) {
      const { x, y } = corner(square);
      el("text", { x: x + 93, y: y + 24, class: "num word" }, layer).textContent = word;
    }
  }

  /* The straight line from a to b, its length and the unit vector across it. */
  function line(a, b) {
    const length = Math.hypot(b.x - a.x, b.y - a.y);
    const across = { x: (a.y - b.y) / length, y: (b.x - a.x) / length };
    const at = (t, side) => ({
      x: a.x + (b.x - a.x) * t + across.x * side,
      y: a.y + (b.y - a.y) * t + across.y * side,
    });
    return { length, at };
  }

  const xy = (p) => `${p.x.toFixed(1)} ${p.y.toFixed(1)}`;

  function drawLadder(layer, foot, top) {
    const { length, at } = line(center(foot), center(top));
    let d = `M${xy(at(0, -14))}L${xy(at(1, -14))}M${xy(at(0, 14))}L${xy(at(1, 14))}`;
    const steps = Math.max(2, Math.round(length / 34));
    for (let i = 1; i < steps; i++) d += `M${xy(at(i / steps, -14))}L${xy(at(i / steps, 14))}`;
    el("path", { d, class: "ladder" }, layer);
  }

  function snakePath(head, tail) {
    const { length, at } = line(center(head), center(tail));
    const bend = Math.min(70, length * 0.25);
    return `M${xy(at(0, 0))}C${xy(at(0.33, bend))} ${xy(at(0.67, -bend))} ${xy(at(1, 0))}`;
  }

  function drawSnake(layer, head, tail) {
    el("path", { d: snakePath(head, tail), class: "snake" }, layer);
    const { x, y } = center(head);
    el("circle", { cx: x, cy: y, r: 18, class: "head" }, layer);
    for (const dx of [-7, 7]) el("circle", { cx: x + dx, cy: y - 4, r: 4, class: "eye" }, layer);
  }

  function describeBoard() {
    const list = (jumps) => Object.entries(jumps).map(([a, b]) => `${a} to ${b}`).join(", ");
    let where = "";
    if (settings.mode === "solo") where = ` You are on square ${game.square}.`;
    if (settings.mode === "race") {
      where = ` You are on square ${game.squares[0]}, the other player on ${game.squares[1]}.`;
    }
    const label = `Board of ${board.n} squares. Ladders: ${list(board.ladders)}. Snakes: ${list(board.snakes)}.${where}`;
    $("board").setAttribute("aria-label", label);
  }

  /* ---------- pawns ---------- */

  function drawPawns() {
    const layer = $("pawns");
    const you = el("g", { class: "pawn", id: "pawn0" }, layer);
    el("circle", { r: 24, class: "you" }, you);
    if (settings.mode === "race") {
      el("text", { y: 9, class: "you-text" }, you).textContent = "Y";
      const them = el("g", { class: "pawn", id: "pawn1" }, layer);
      el("path", { d: "M0 -30 30 0 0 30 -30 0Z", class: "them" }, them);
      el("text", { y: 9, class: "them-text" }, them).textContent = "O";
    }
  }

  function placePawn(who, square) {
    const pawn = $(`pawn${who}`);
    if (!pawn) return;
    const { x, y } = center(square);
    const dx = settings.mode === "race" ? (who ? 22 : -22) : 0;
    pawn.style.transform = `translate(${x + dx}px, ${y + 13}px)`;
  }

  function markLast(from, to) {
    const layer = $("last");
    layer.replaceChildren();
    for (const [square, name] of [[from, "from"], [to, "to"]]) {
      const { x, y } = corner(square);
      el("rect", { x: x + 4, y: y + 4, width: 92, height: tall() - 8, class: name }, layer);
    }
  }

  /* Walk to the square the die points at, then take the ladder or snake. */
  async function animate(who, from, die, to) {
    const current = run;
    // With reduced motion the pawn goes straight to where the move ends.
    const landing = stillMotion.matches ? to : from + die <= board.n ? from + die : from;
    if (settings.mode !== "rewards") markLast(from, to);
    placePawn(who, landing);
    if (stillMotion.matches) return;
    await wait(HOP);
    if (current !== run || landing === to) return;
    placePawn(who, to);
    await wait(HOP);
  }

  /* ---------- telling what happened ---------- */

  function describeMove(name, move, to) {
    const rolled = `${name} rolled ${move.die}`;
    const you = name === "You";
    if (move.event === "invalid") return `${rolled}. Too far: ${you ? "you stay" : "it stays"} on ${to}.`;
    if (move.event === "ladder") return `${rolled} and climbed to ${to}.`;
    if (move.event === "snake") return `${rolled} and slid down to ${to}.`;
    if (move.event === "goal") return `${rolled} and reached ${to}.`;
    return `${rolled} and moved to ${to}.`;
  }

  /* ---------- solo ---------- */

  async function playSolo(die, name) {
    const current = run;
    const { game: next, move } = R.playSolo(board, game, die);
    game = next;
    busy = true;
    showBest = false;
    const points = `${move.points >= 0 ? "+" : ""}${move.points.toFixed(1)}`;
    say(`${describeMove(name, move, move.square)} Points: ${points}.`);
    render();
    await animate(0, move.from, die, move.square);
    if (current !== run) return;
    busy = watching && !game.over;
    if (game.over) finishSolo(name);
    render();
  }

  function finishSolo(name) {
    const best = soloSolution().policy;
    const perfect = { moves: R.route(board, best).dice.length, score: R.policyValue(board, best).value };
    const who = name === "You" ? "You" : "The agent";
    const end = game.won
      ? `${who} reached ${board.n} in ${count(game.moves, "move")}.`
      : `Out of moves: ${who.toLowerCase()} stopped on square ${game.square}.`;
    sayMore(`${end} The perfect player needs ${count(perfect.moves, "move")}.`);
    showResult([
      [name === "You" ? "You" : "Trained agent", game.won ? game.moves : `${game.moves}, not finished`, game.score],
      ["Perfect player", perfect.moves, perfect.score],
    ]);
  }

  function showResult(lines) {
    const body = $("result").querySelector("tbody");
    body.replaceChildren(...lines.map(([name, moves, score]) => {
      const row = document.createElement("tr");
      for (const [tag, text] of [["th", name], ["td", moves], ["td", score.toFixed(1)]]) {
        const cell = document.createElement(tag);
        cell.textContent = text;
        row.appendChild(cell);
      }
      return row;
    }));
    $("result").hidden = false;
  }

  async function watchAgent() {
    reset();
    const current = run;
    watching = true;
    busy = true;
    render();
    while (!game.over) {
      await playSolo(R.storedDie(POLICIES.solo[board.n], game.square - 1), "The agent");
      await wait(HOP);
      if (current !== run) return;
    }
  }

  /* ---------- race ---------- */

  async function playRace(die) {
    const current = run;
    busy = true;
    const mine = await raceTurn(die);
    if (current !== run) return;
    say(mine);
    if (game.over) return finishRace();
    await wait(HOP);
    if (current !== run) return;
    await opponentTurn();
  }

  async function opponentTurn() {
    const current = run;
    busy = true;
    render();
    const n = board.n;
    const context = {};
    if (settings.opponent === "perfect") context.solution = duelSolution();
    else if (settings.opponent !== "rule") context.digits = POLICIES[settings.opponent][n];
    const die = R.chooseDie(settings.opponent, board, game.squares[1], game.squares[0], context, random);
    const theirs = await raceTurn(die);
    if (current !== run) return;
    sayMore(theirs);
    if (game.over) return finishRace();
    busy = false;
    render();
  }

  /* Play one die for whoever's turn it is, move the pawns and return the sentence. */
  async function raceTurn(die) {
    const current = run;
    const { game: next, move } = R.playRace(board, game, die);
    game = next;
    showBest = false;
    let text = describeMove(move.who ? "The other player" : "You", move, move.to);
    if (move.captured) {
      text += move.who ? " You are sent back to square 1." : " That sends the other player back to square 1.";
    }
    render();
    await animate(move.who, move.from, die, move.to);
    if (current === run && move.captured) placePawn(1 - move.who, 1);
    return text;
  }

  function finishRace() {
    const end = game.winner === 0 ? "You win." : game.winner === 1 ? "The other player wins." : "Both are out of moves. Nobody wins.";
    sayMore(end);
    busy = false;
    render();
  }

  /* The solver's answer for the position in front of the player. */
  function renderAnswer(marks) {
    const show = settings.answers && !busy && !game.over;
    if (!show) {
      $("answer").textContent = "";
      return;
    }
    const limit = R.moveLimit(board);
    const [me, other] = game.squares;
    const left = [limit - game.moves[0], limit - game.moves[1]];
    const solution = duelSolution();
    const here = R.outcome(solution, me, other, left[0], left[1]);
    $("answer").textContent = {
      [R.WIN]: `With perfect play you win in ${count(here.moves, "move")}.`,
      [R.DRAW]: "Nobody can force a win.",
      [R.LOSS]: `You are lost: against perfect play the other player wins in ${count(here.moves, "move")}.`,
    }[here.result];
    const words = { [R.WIN]: "Win", [R.DRAW]: "Draw", [R.LOSS]: "Lose" };
    R.dieOutcomes(board, solution, me, other, left[0], left[1]).forEach((o, i) => {
      marks[i] = words[o.result];
    });
  }

  /* ---------- break the rewards ---------- */

  function solveRewards() {
    const rewards = R.rewardsFor(settings.bonus);
    path = R.route(board, R.valueIteration(board, rewards, settings.gamma).policy);
    drawRoute();
    const limit = R.moveLimit(board);
    if (path.loopStart === null) {
      const moves = path.dice.length;
      const late = moves > limit ? ` That is more than the game's limit of ${limit}.` : "";
      $("verdict").textContent = `Finishes in ${count(moves, "move")}.${late}`;
    } else {
      $("verdict").textContent = `Never finishes. It circles ${R.lapSquares(path).join(", ")} for ever, because that earns more points than finishing.`;
    }
    const step = R.route(board, R.valueIteration(board, R.STEP_COST, settings.gamma).policy);
    const fewest = step.dice.length === R.shortestMoves(board)[1] ? ", the fewest possible" : "";
    $("step-verdict").textContent = step.loopStart === null
      ? `If every move costs 1 point instead (ladders and snakes too), it finishes in ${count(step.dice.length, "move")}${fewest}.`
      : "If every move costs 1 point instead, it still circles.";
  }

  function drawRoute() {
    const layer = $("route");
    const used = $("used");
    layer.replaceChildren();
    used.replaceChildren();
    path.dice.forEach((die, k) => {
      const from = path.squares[k];
      const landing = Math.min(from + die, board.n);
      const lap = path.loopStart !== null && k >= path.loopStart;
      const a = center(from);
      const b = center(landing);
      const { at } = line(a, b);
      const d = `M${xy(a)}Q${xy(at(0.5, -34))} ${xy(b)}`;
      el("path", { d, class: lap ? "route lap" : "route", "marker-end": "url(#tip)" }, layer);
      const to = path.squares[k + 1];
      if (to > landing) el("path", { d: `M${xy(center(landing))}L${xy(center(to))}`, class: "used" }, used);
      if (to < landing) el("path", { d: snakePath(landing, to), class: "used" }, used);
    });
    for (const square of R.lapSquares(path)) {
      const { x, y } = corner(square);
      el("rect", { x: x + 5, y: y + 5, width: 90, height: tall() - 10, class: "ring" }, layer);
    }
  }

  function lapText(moves) {
    if (path.loopStart === null) return `Moves: ${moves}.`;
    return `Moves: ${moves}. Laps completed: ${R.lapsDone(path, moves)}.`;
  }

  /* Walk the route from square 1; a finishing route ends at the goal, a circle never does.
     The first `jumped` moves are made at once. */
  async function walk(jumped = 0) {
    reset();
    const current = run;
    walking = true;
    render();
    let square = 1;
    for (let moves = 0; ; ) {
      setInstant(moves < jumped);
      if (path.loopStart === null && moves === path.dice.length) break;
      const k = R.moveIndex(path, moves);
      await animate(0, square, path.dice[k], path.squares[k + 1]);
      if (current !== run) return;
      square = path.squares[k + 1];
      moves += 1;
      $("laps").textContent = lapText(moves);
      await wait(HOP);
      if (current !== run) return;
    }
    setInstant(false);
    walking = false;
    render();
  }

  /* ---------- page state ---------- */

  function render() {
    const mode = settings.mode;
    document.body.dataset.mode = mode;
    for (const node of document.querySelectorAll("[data-modes]")) {
      node.hidden = !node.dataset.modes.split(" ").includes(mode);
    }
    for (const button of document.querySelectorAll("nav button")) {
      button.setAttribute("aria-pressed", button.dataset.mode === mode);
    }
    $("new-board").hidden = mode !== "rewards" || boardKey() !== "random";
    $("intro").textContent = INTRO[mode];
    $("rules").textContent = RULES_LINE[mode];
    $("opponent-note").textContent = OPPONENT_NOTE[settings.opponent];
    $("bonus-out").textContent = settings.bonus;
    $("walk").textContent = walking ? "Stop walking" : "Walk the route";
    if (mode === "rewards") {
      describeBoard();
      return;
    }
    renderStats();
    renderDice();
    describeBoard();
  }

  function renderStats() {
    const limit = R.moveLimit(board);
    $("stats").textContent = settings.mode === "solo"
      ? `Square ${game.square}. Moves ${game.moves} of ${limit}. Score ${game.score.toFixed(1)}.`
      : `You: square ${game.squares[0]}, ${game.moves[0]} of ${limit} moves. Other: square ${game.squares[1]}, ${game.moves[1]} of ${limit}.`;
  }

  function renderDice() {
    const marks = new Array(6).fill("");
    const best = new Array(6).fill(false);
    if (settings.mode === "race") renderAnswer(marks);
    if (settings.mode === "solo" && showBest && !game.over) {
      for (const die of hintDice()) {
        best[die - 1] = true;
        marks[die - 1] = "Best";
      }
    }
    const off = busy || game.over;
    document.querySelectorAll("#dice button").forEach((button, i) => {
      button.setAttribute("aria-disabled", off);
      button.setAttribute("aria-label", marks[i] ? `Roll ${i + 1}: ${marks[i]}` : `Roll ${i + 1}`);
      button.classList.toggle("best", best[i]);
      button.querySelector(".mark").textContent = marks[i];
    });
    $("best").setAttribute("aria-disabled", off);
  }

  /* A new game (or a newly solved board) with the current settings. */
  function reset() {
    run += 1;
    busy = false;
    walking = false;
    watching = false;
    showBest = false;
    const key = boardKey();
    board = key === "random"
      ? R.randomBoard(100, 8, 8, R.seededRandom(settings.seed))
      : R.BOARD_DATA[key];
    $("result").hidden = true;
    $("laps").textContent = "";
    $("answer").textContent = "";
    drawBoard();
    if (settings.mode === "solo") {
      game = R.newSolo();
      say("Pick a die with the buttons or the keys 1 to 6.");
    } else if (settings.mode === "race") {
      game = R.newRace(settings.starter);
      say(settings.starter ? "The other player starts." : "You start. Pick a die.");
    } else {
      solveRewards();
    }
    placePawn(0, 1);
    placePawn(1, 1);
    render();
    if (settings.mode === "race" && settings.starter) return opponentTurn();
    return Promise.resolve();
  }

  function play(die) {
    if (settings.mode === "rewards" || busy || game.over) return Promise.resolve();
    return settings.mode === "solo" ? playSolo(die, "You") : playRace(die);
  }

  function fillBoardChoice() {
    const keys = settings.mode === "rewards" ? ["30", "50", "100", "trap", "random"] : ["30", "50", "100"];
    $("board-choice").replaceChildren(...keys.map((key) => new Option(BOARD_NAMES[key], key)));
    $("board-choice").value = boardKey();
  }

  function setMode(mode) {
    settings.mode = mode;
    fillBoardChoice();
    return reset();
  }

  /* ---------- controls ---------- */

  function makeDice() {
    for (const die of R.DICE) {
      const button = document.createElement("button");
      button.type = "button";
      const face = el("svg", { viewBox: "0 0 48 48", "aria-hidden": "true" }, button);
      el("rect", { x: 3, y: 3, width: 42, height: 42, rx: 9 }, face);
      for (const [cx, cy] of PIPS[die]) el("circle", { cx, cy, r: 4 }, face);
      const mark = document.createElement("span");
      mark.className = "mark";
      button.appendChild(mark);
      button.addEventListener("click", () => play(die));
      $("dice").appendChild(button);
    }
  }

  function bindControls() {
    for (const button of document.querySelectorAll("nav button")) {
      button.addEventListener("click", () => setMode(button.dataset.mode));
    }
    $("board-choice").addEventListener("change", (event) => {
      settings.boardKey[settings.mode] = event.target.value;
      reset();
    });
    $("new-board").addEventListener("click", () => {
      settings.seed = 1 + Math.floor(Math.random() * 1e6);
      solved.clear();
      reset();
    });
    $("opponent").addEventListener("change", (event) => {
      settings.opponent = event.target.value;
      reset();
    });
    $("starter").addEventListener("change", (event) => {
      settings.starter = event.target.value === "them" ? 1 : 0;
      reset();
    });
    $("answers").addEventListener("change", (event) => {
      settings.answers = event.target.checked;
      render();
    });
    $("bonus").addEventListener("input", (event) => {
      settings.bonus = Number(event.target.value);
      reset();
    });
    for (const radio of document.querySelectorAll("input[name=gamma]")) {
      radio.addEventListener("change", () => {
        settings.gamma = Number(radio.value);
        reset();
      });
    }
    $("best").addEventListener("click", () => {
      if (busy || game.over) return;
      showBest = true;
      render();
      const dice = hintDice();
      const last = dice.pop();
      say(`The best die here is ${dice.length ? `${dice.join(", ")} or ${last}` : last}.`);
    });
    $("watch").addEventListener("click", watchAgent);
    $("new-game").addEventListener("click", () => reset());
    $("walk").addEventListener("click", () => (walking ? reset() : walk()));
    document.addEventListener("keydown", (event) => {
      if (event.ctrlKey || event.altKey || event.metaKey || event.repeat) return;
      if (event.target.closest("select, textarea, input[type=range]")) return;
      if (/^[1-6]$/.test(event.key)) play(Number(event.key));
    });
  }

  /* ---------- the hash ---------- */

  function readHash() {
    const hash = new URLSearchParams(window.location.hash.slice(1));
    const choose = (name, allowed) => (allowed.includes(hash.get(name)) ? hash.get(name) : null);
    const whole = (name, lo, hi) => {
      const value = Number(hash.get(name));
      return hash.has(name) && Number.isInteger(value) && value >= lo && value <= hi ? value : null;
    };
    settings.mode = choose("mode", ["solo", "race", "rewards"]) ?? settings.mode;
    const keys = settings.mode === "rewards" ? ["30", "50", "100", "trap", "random"] : ["30", "50", "100"];
    settings.boardKey[settings.mode] = choose("board", keys) ?? boardKey();
    settings.seed = whole("seed", 0, 1e9) ?? settings.seed;
    settings.bonus = whole("bonus", 0, 40) ?? settings.bonus;
    settings.gamma = Number(choose("gamma", ["0.9", "0.95", "0.99"]) ?? settings.gamma);
    settings.opponent = choose("opponent", Object.keys(OPPONENT_NOTE)) ?? settings.opponent;
    if (hash.has("start")) settings.starter = hash.get("start") === "them" ? 1 : 0;
    if (hash.has("answer")) settings.answers = hash.get("answer") === "1";
    const rng = whole("rng", 0, 1e9);
    random = rng === null ? Math.random : R.seededRandom(rng);
    return {
      moves: (hash.get("moves") ?? "").split(",").map(Number).filter((d) => R.DICE.includes(d)),
      walk: whole("walk", 1, 1000),
      best: hash.get("best") === "1",
    };
  }

  function syncControls() {
    $("opponent").value = settings.opponent;
    $("starter").value = settings.starter ? "them" : "you";
    $("answers").checked = settings.answers;
    $("bonus").value = settings.bonus;
    for (const radio of document.querySelectorAll("input[name=gamma]")) {
      radio.checked = Number(radio.value) === settings.gamma;
    }
  }

  async function start() {
    const todo = readHash();
    syncControls();
    solved.clear();
    setInstant(todo.moves.length > 0);
    const done = setMode(settings.mode);
    const current = run;
    await done;
    for (const die of todo.moves) {
      if (current !== run) return;
      await play(die);
    }
    setInstant(false);
    if (todo.best && settings.mode === "solo") $("best").click();
    if (todo.walk !== null && settings.mode === "rewards") await walk(todo.walk);
  }

  makeDice();
  bindControls();
  window.addEventListener("hashchange", start);
  start();
})();
