// The real page in a headless Chrome, Chromium or Edge, driven over the DevTools protocol.
// Run with: node --test web/page.test.mjs (BROWSER_PATH picks the browser).
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, describe, test } from "node:test";

const PAGE = new URL("./index.html", import.meta.url).href;
const FOLDER = new URL("./", import.meta.url).href;
const { env, platform } = process;
const windows = ["Google/Chrome/Application/chrome", "Chromium/Application/chrome", "Microsoft/Edge/Application/msedge"]
  .flatMap((app) => [env.ProgramFiles, env["ProgramFiles(x86)"], env.LOCALAPPDATA].map((root) => root && join(root, `${app}.exe`)));
const mac = ["Google Chrome", "Chromium", "Microsoft Edge"].map((name) => `/Applications/${name}.app/Contents/MacOS/${name}`);
const linux = ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge"]
  .flatMap((name) => [`/usr/bin/${name}`, `/snap/bin/${name}`]);
const usual = platform === "win32" ? windows : platform === "darwin" ? mac : linux;
const browser = [env.BROWSER_PATH, ...usual].find((path) => path && existsSync(path));
const missing = "no Chrome, Chromium or Edge found; set BROWSER_PATH";
if (!browser && env.CI) test("a browser is installed", () => assert.fail(missing));

let child, socket, profile, session;
let lastId = 0;
const pending = new Map();
const errors = [];
const requests = [];
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

function send(method, params = {}) {
  socket.send(JSON.stringify({ id: ++lastId, method, params, sessionId: session }));
  return new Promise((resolve, reject) => pending.set(lastId, { resolve, reject }));
}

function receive({ data }) {
  const { id, result, error, method, params } = JSON.parse(data);
  if (id) {
    const call = pending.get(id);
    pending.delete(id);
    error ? call.reject(new Error(error.message)) : call.resolve(result);
  } else if (method === "Runtime.exceptionThrown") errors.push(params.exceptionDetails.exception?.description);
  else if (method === "Runtime.consoleAPICalled" && ["error", "warning", "assert"].includes(params.type)) errors.push(JSON.stringify(params.args));
  else if (method === "Log.entryAdded" && params.entry.level === "error") errors.push(params.entry.text);
  else if (method === "Network.requestWillBeSent") requests.push(params.request.url);
}

async function open() {
  profile = mkdtempSync(join(tmpdir(), "smartdice-page-"));
  const flags = ["--headless=new", "--disable-gpu", "--no-first-run", "--remote-debugging-port=0", `--user-data-dir=${profile}`];
  if (env.CI) flags.push("--no-sandbox");
  child = spawn(browser, [...flags, "about:blank"], { stdio: "ignore" });
  const portFile = join(profile, "DevToolsActivePort");
  let lines = [];
  // Up to a minute: on a fresh computer the first start of a browser can be very slow.
  for (let i = 0; i < 1200 && lines.length < 2; i++) {
    await sleep(50);
    if (existsSync(portFile)) lines = readFileSync(portFile, "utf8").trim().split("\n");
  }
  assert.equal(lines.length, 2, `the browser did not start (exit code ${child.exitCode})`);
  socket = new WebSocket(`ws://127.0.0.1:${lines[0]}${lines[1]}`);
  await new Promise((resolve, reject) => Object.assign(socket, { onopen: resolve, onerror: reject, onmessage: receive }));
  const { targetId } = await send("Target.createTarget", { url: "about:blank" });
  session = (await send("Target.attachToTarget", { targetId, flatten: true })).sessionId;
  for (const domain of ["Runtime", "Log", "Network", "Page"]) await send(`${domain}.enable`);
}

async function close() {
  const exited = child && child.exitCode === null ? new Promise((done) => child.once("exit", done)) : null;
  if (socket?.readyState === WebSocket.OPEN) {
    session = undefined;
    send("Browser.close").catch(() => {});
  } else child?.kill();
  const timer = setTimeout(() => child?.kill(), 5000);
  await exited;
  clearTimeout(timer);
  socket?.close();
  if (profile) rmSync(profile, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
}

/* ---------- what a visitor does and sees ---------- */
async function run(expression) {
  const { result, exceptionDetails } = await send("Runtime.evaluate", { expression, returnByValue: true });
  if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
  return result.value;
}
async function until(expression, what = expression) {
  for (const end = Date.now() + 5000; Date.now() < end; await sleep(20)) if (await run(expression)) return;
  assert.fail(`timed out waiting for ${what}`);
}
async function view(width, motion = "reduce") {
  await send("Emulation.setDeviceMetricsOverride", { width, height: 900, deviceScaleFactor: 1, mobile: width < 700 });
  await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-reduced-motion", value: motion }] });
}
async function go(hash = "") {
  await send("Page.navigate", { url: "about:blank" });
  await send("Page.navigate", { url: PAGE + hash });
  await until(`location.href.startsWith("file:") && document.readyState === "complete"`);
}
async function click(selector) {
  const { x, y } = await run(`{ const node = document.querySelector('${selector}'); node.scrollIntoView({ block: "center" });
    const box = node.getBoundingClientRect(); ({ x: box.x + box.width / 2, y: box.y + box.height / 2 }) }`);
  for (const type of ["mousePressed", "mouseReleased"]) await send("Input.dispatchMouseEvent", { type, x, y, button: "left", clickCount: 1 });
}
async function press(key, code = key.charCodeAt(0)) {
  const event = { key, windowsVirtualKeyCode: code };
  await send("Input.dispatchKeyEvent", { ...event, type: "keyDown", text: key.length === 1 ? key : undefined });
  await send("Input.dispatchKeyEvent", { ...event, type: "keyUp" });
}
const text = (id) => run(`document.getElementById("${id}").checkVisibility() ? document.getElementById("${id}").innerText : ""`);
const unlocked = () => run(`[...document.querySelectorAll("#dice button")].filter((b) => b.getAttribute("aria-disabled") !== "true").length`);
const choose = (id, value) => run(`{ const s = document.getElementById("${id}"); s.value = "${value}"; s.dispatchEvent(new Event("change")); }`);
const die = (n) => `#dice button:nth-child(${n})`;

/* Ask for the best die and play it until the game is over. */
async function followHint(how) {
  for (let moves = 0; (await unlocked()) > 0; moves++) {
    assert.ok(moves < 60, "the game does not end");
    const before = await text("stats");
    await click("#best");
    const best = await run(`[...document.querySelectorAll("#dice button")].findIndex((b) => b.innerText.includes("Best")) + 1`);
    assert.ok(best, "no die is marked as best");
    if (how === "keys") await press(String(best));
    else await click(die(best));
    await until(`document.getElementById("stats").innerText !== ${JSON.stringify(before)}`, "the move");
  }
}

/* Where the pawn is drawn: the number of the square under its middle. */
const pawnSquare = () => run(`{
  const pawn = document.querySelector("#pawn0 circle").getBoundingClientRect();
  const x = pawn.x + pawn.width / 2, y = pawn.y + pawn.height / 2;
  const inside = (b) => x > b.left && x < b.right && y > b.top && y < b.bottom;
  1 + [...document.querySelectorAll("#board .cell")].findIndex((cell) => inside(cell.getBoundingClientRect())) }`);

describe("the page in a browser", { skip: browser ? false : missing, timeout: 180000 }, () => {
  before(async () => { await open(); await view(1200); });
  after(close);

  test("opens without console errors and loads only its own files", async () => {
    await go();
    for (const mode of ["race", "rewards", "solo"]) {
      await click(`nav button[data-mode=${mode}]`);
      await until(`document.querySelector("nav button[data-mode=${mode}]").getAttribute("aria-pressed") === "true"`);
    }
    assert.match(await text("say"), /Pick a die/);
    assert.deepEqual(errors, []);
    assert.ok(requests.length >= 4, "no requests were seen");
    assert.deepEqual(requests.filter((url) => !url.startsWith(FOLDER) && !url.startsWith("data:") && url !== "about:blank"), []);
  });

  for (const how of ["clicks", "keys"]) {
    test(`solo: the three boards can be played to the goal with ${how}`, async () => {
      await go();
      for (const n of [30, 50, 100]) {
        await choose("board-choice", n);
        await followHint(how);
        assert.match(await text("say"), new RegExp(`You reached ${n} in \\d+ moves\\. The perfect player needs \\d+ moves\\.`));
        assert.match(await text("result"), /Perfect player/);
      }
    });
  }

  test("solo: the best die still reaches the goal late in a game", async () => {
    for (const [n, moves, stats] of [
      [50, "1,1,1,1,1,1,1,1,3,1,1,1,1,1,1,3,1,1,2,6", /^Square 7\. Moves 20 of 25\./],
      [100, `3${",4".repeat(38)}`, /^Square 4\. Moves 39 of 50\./],
    ]) {
      await go(`#board=${n}&moves=${moves}`);
      assert.match(await text("stats"), stats);
      await followHint("clicks");
      assert.match(await text("say"), new RegExp(`You reached ${n} in`));
    }
  });

  test("changing the board during an animated move leaves a clean new game", async () => {
    await view(1200, "no-preference");
    await go("#board=50");
    await click(die(2)); // to square 3 and then up the ladder
    assert.equal(await unlocked(), 0, "the move is not animated");
    await choose("board-choice", "30");
    assert.match(await text("stats"), /^Square 1\. Moves 0 of 15\./);
    assert.equal(await unlocked(), 6);
    // A late update of the old move would come before this new, equally long step ends.
    await click(die(1));
    await until(`document.querySelector("#dice button").getAttribute("aria-disabled") === "false" && document.getAnimations().length === 0`, "the new move");
    assert.equal(await pawnSquare(), 2);
    assert.match(await text("stats"), /^Square 2\. Moves 1 of 15\./);
    assert.match(await text("say"), /^You rolled 1 and moved to 2\./);
    await view(1200);
  });

  test("race: the same address gives the same race, and the dice are locked after it", async () => {
    const seen = async () => [await text("say"), await text("stats"), await run(`document.getElementById("pawns").innerHTML`)];
    // Always rolling 3 gives races whose end depends much on the other player's random moves.
    for (const [n, dice] of [[30, 15], [100, 50]]) {
      const address = `#mode=race&board=${n}&opponent=rule&rng=7&moves=${Array(dice).fill(3).join(",")}`;
      await go(address);
      const first = await seen();
      assert.match(first[0], /(You win|The other player wins|Nobody wins)\.$/);
      assert.equal(await unlocked(), 0);
      await click(die(3));
      await press("3");
      assert.deepEqual(await seen(), first);
      await go(address);
      assert.deepEqual(await seen(), first);
    }
  });

  test("rewards: ladders worth 20 points make the trap board circle, worth 0 they do not", async () => {
    await go("#mode=rewards&board=trap&bonus=20");
    assert.match(await text("verdict"), /^Never finishes\. It circles 9, 16, 2 for ever/);
    await run(`document.getElementById("bonus").focus()`);
    await press("Home", 36);
    await until(`document.getElementById("bonus-out").innerText === "0"`);
    assert.match(await text("verdict"), /^Finishes in \d+ moves\./);
  });

  test("360 pixels wide, no mode scrolls sideways", async () => {
    await view(360);
    for (const hash of ["#board=30&moves=2,6,6,6", "#mode=race&answer=1&moves=6", "#mode=rewards&board=trap&walk=9"]) {
      await go(hash);
      assert.equal(await run("innerWidth"), 360, hash);
      assert.ok((await run("document.documentElement.scrollWidth")) <= 360, `${hash} is too wide`);
    }
    await view(1200);
  });

  test("nothing went wrong on the way", () => assert.deepEqual(errors, []));
});
