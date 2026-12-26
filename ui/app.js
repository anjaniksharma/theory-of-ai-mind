// Play screen for a seated human (ARCHITECTURE.md §8.2). It uses the Board API with this seat's token and renders
// only this seat's view, exactly as cardcli does. Credentials arrive in the URL fragment (#game=…&token=…), which
// browsers never send to the server, and are kept in sessionStorage for this tab only.

const SUITS = {
  S: { name: "spades", symbol: "♠", red: false },
  H: { name: "hearts", symbol: "♥", red: true },
  D: { name: "diamonds", symbol: "♦", red: true },
  C: { name: "clubs", symbol: "♣", red: false },
};
const SUIT_ORDER = ["S", "H", "D", "C"];
const RANK_NAMES = { A: "Ace", K: "King", Q: "Queen", J: "Jack", T: "10" };
const PHASES = { passing: "passing cards", trump: "naming trumps", discard: "exchanging with the kitty", play: "playing" };
const STORAGE_KEY = "cardlab.seat";

const state = {
  game: null,
  token: null,
  view: null,
  cursor: -1,
  ended: false,
  busy: false,
  selected: new Set(),
  seenTrickCards: new Set(),
  refreshTimer: null,
};

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const signed = (n) => (n > 0 ? `+${n}` : `${n}`);
const capital = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const rankText = (code) => (code[0] === "T" ? "10" : code[0]);
const cardText = (code) => rankText(code) + SUITS[code[1]].symbol;
const nameOf = (seat) => (seat === state.view.seat ? "You" : `Seat ${seat}`);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// ---- credentials -------------------------------------------------------------------------------------------------

function readCredentials() {
  const params = new URLSearchParams(location.hash.slice(1));
  const fromUrl = { game: params.get("game"), token: params.get("token") };
  if (fromUrl.game && fromUrl.token) {
    saveCredentials(fromUrl);
    history.replaceState(null, "", location.pathname + location.search); // keep the token out of the address bar
    return fromUrl;
  }
  try {
    const saved = JSON.parse(sessionStorage.getItem(STORAGE_KEY) || "null");
    if (saved?.game && saved?.token) return saved;
  } catch {
    // storage unavailable (private window, blocked site data): fall back to asking
  }
  return null;
}

function saveCredentials(credentials) {
  try {
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(credentials));
  } catch {
    // not fatal: the page works for this load without storage
  }
}

function parsePasted(text) {
  const hash = text.includes("#") ? text.slice(text.indexOf("#") + 1) : "";
  const params = new URLSearchParams(hash);
  if (params.get("game") && params.get("token")) return { game: params.get("game"), token: params.get("token") };
  const values = {};
  for (const line of text.split(/\r?\n/)) {
    const match = line.match(/^\s*(CARDCLI_GAME|CARDCLI_TOKEN)\s*=\s*(\S+)/);
    if (match) values[match[1]] = match[2];
  }
  return values.CARDCLI_GAME && values.CARDCLI_TOKEN ? { game: values.CARDCLI_GAME, token: values.CARDCLI_TOKEN } : null;
}

function askForCredentials(message = "") {
  const dialog = $("connect-dialog");
  $("connect-error").textContent = message;
  $("connect-form").onsubmit = (event) => {
    const credentials = parsePasted($("connect-text").value);
    if (!credentials) {
      event.preventDefault();
      $("connect-error").textContent = "That doesn't contain a game id and token.";
      return;
    }
    saveCredentials(credentials);
    Object.assign(state, credentials);
    start();
  };
  if (!dialog.open) dialog.showModal();
}

// ---- API ---------------------------------------------------------------------------------------------------------

async function api(path, options = {}) {
  const response = await fetch(`/games/${encodeURIComponent(state.game)}${path}`, {
    ...options,
    headers: { Authorization: `Bearer ${state.token}`, "Content-Type": "application/json" },
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      detail = (await response.json()).detail ?? detail;
    } catch {
      // not JSON: keep the status text
    }
    const error = new Error(detail);
    error.status = response.status;
    throw error;
  }
  return response.json();
}

async function refresh() {
  state.view = await api("/view");
  render();
}

function scheduleRefresh() {
  clearTimeout(state.refreshTimer);
  state.refreshTimer = setTimeout(() => refresh().catch(showError), 80);
}

// Live events, read from the server-sent event stream with fetch so the token can travel in a header. A stream can
// die silently (laptop sleep, a suspended background tab, a network change), so a watchdog reconnects when nothing
// arrives for a while; the server sends a keepalive every 15 s. Reconnecting resumes after the last event seen.
const STALL_MS = 40000;
const connection = { abort: null, wake: null };

async function follow() {
  let failures = 0;
  while (!state.ended) {
    const controller = new AbortController();
    connection.abort = () => controller.abort();
    let watchdog = setTimeout(() => controller.abort(), STALL_MS);
    const alive = () => {
      clearTimeout(watchdog);
      watchdog = setTimeout(() => controller.abort(), STALL_MS);
    };
    try {
      const url = `/games/${encodeURIComponent(state.game)}/stream?after_seq=${state.cursor}`;
      const response = await fetch(url, { headers: { Authorization: `Bearer ${state.token}` }, signal: controller.signal });
      if (!response.ok) throw new Error(`event stream: HTTP ${response.status}`);
      setConnected(true);
      if (failures) scheduleRefresh();
      failures = 0;
      const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        alive();
        buffer += value;
        let end;
        while ((end = buffer.indexOf("\n\n")) >= 0) {
          handleFrame(buffer.slice(0, end));
          buffer = buffer.slice(end + 2);
        }
      }
    } catch (error) {
      console.warn("event stream:", error);
      failures += 1;
    } finally {
      clearTimeout(watchdog);
    }
    if (state.ended) break;
    if (failures) setConnected(false);
    await new Promise((resolve) => {
      connection.wake = resolve;
      setTimeout(resolve, failures > 3 ? 4000 : 1000);
    });
  }
  setConnected(true);
}

// Coming back to the tab, or back online: catch up now rather than whenever the old connection notices it is dead.
function reconnectNow() {
  if (document.visibilityState !== "visible" || !state.view || state.ended) return;
  scheduleRefresh();
  connection.abort?.();
  connection.wake?.();
}
document.addEventListener("visibilitychange", reconnectNow);
window.addEventListener("online", reconnectNow);

function setConnected(connected) {
  const light = $("connection");
  light.classList.toggle("down", !connected);
  light.textContent = connected ? "Live" : "Reconnecting…";
  light.title = connected ? "Receiving live updates" : "Lost the connection to the game server; retrying";
}

function handleFrame(frame) {
  let kind = "message";
  const data = [];
  for (const line of frame.split("\n")) {
    if (line.startsWith("event:")) kind = line.slice(6).trim();
    else if (line.startsWith("data:")) data.push(line.slice(5).trim());
  }
  if (!data.length) return; // keepalive comment
  const item = JSON.parse(data.join("\n"));
  if (kind === "end") {
    state.ended = true;
  } else {
    state.cursor = Math.max(state.cursor, item.seq);
    addLog(item.text);
    if (item.type === "hand_scored") toast(item.text, "info", 7000);
    if (item.type === "game_over" && state.view) {
      // Show the result from the (public) event itself, in case the server goes away before the next refresh.
      const { reason, winners, scores } = item.payload;
      state.view = { ...state.view, game_over: true, result: { reason, winners, scores }, scores, action_space: null, to_act: [] };
      render();
    }
  }
  scheduleRefresh();
}

async function submit(value) {
  const view = state.view;
  const space = view.action_space;
  if (!space || state.busy) return;
  state.busy = true;
  render();
  try {
    const body = { action: { kind: space.kind, value }, idempotency_key: `${space.kind}:${view.seq}` };
    await api("/actions", { method: "POST", body: JSON.stringify(body) });
    state.selected.clear();
  } catch (error) {
    toast(error.message, "error", 6000);
  } finally {
    state.busy = false;
    await refresh().catch(showError);
  }
}

// ---- rendering ---------------------------------------------------------------------------------------------------

function render() {
  const view = state.view;
  if (!view) return;
  renderHeader(view);
  renderSeats(view);
  renderTrick(view);
  renderPrompt(view);
  renderMe(view);
  renderHand(view);
  renderActions(view);
  renderHandPanel(view);
  renderPast(view);
  renderGameOver(view);
}

function cardEl(code, { button = false } = {}) {
  const suit = SUITS[code[1]];
  const node = el(button ? "button" : "div", `card ${suit.red ? "red" : ""}`);
  if (button) node.type = "button";
  const corner = el("span", "corner");
  corner.append(el("span", "rank", rankText(code)), el("span", "suit", suit.symbol));
  const flipped = corner.cloneNode(true);
  flipped.classList.add("flip");
  node.append(corner, el("span", "pip", suit.symbol), flipped);
  node.setAttribute("aria-label", `${RANK_NAMES[code[0]] ?? rankText(code)} of ${suit.name}`);
  return node;
}

function renderHeader(view) {
  const config = view.config || {};
  const of = config.end === "fixed_hands" ? ` of ${config.hands}` : "";
  $("hand-label").textContent = view.hand_no ? `Hand ${view.hand_no}${of} · Dealer: ${nameOf(view.dealer)}` : "";

  const badge = $("trump-badge");
  badge.replaceChildren();
  if (view.trump) {
    const suit = SUITS[view.trump];
    badge.append(el("span", "", "Trumps"), el("span", `suit ${suit.red ? "red" : ""}`, suit.symbol));
    badge.title = `Trumps: ${suit.name}`;
  } else {
    badge.append(el("span", "muted", "Trumps not named"));
  }

  const scores = $("scores");
  scores.replaceChildren();
  const best = Math.max(...view.scores);
  view.scores.forEach((score, seat) => {
    const chip = el("span", "score");
    chip.classList.toggle("me", seat === view.seat);
    chip.classList.toggle("lead", score === best && score > 0);
    chip.append(el("span", "", nameOf(seat)), el("span", "value", signed(score)));
    scores.append(chip);
  });
}

function cardsLeft(view, seat) {
  if (!view.hand_no) return 0;
  return 16 - view.tricks.length - (view.current_trick.some((play) => play.seat === seat) ? 1 : 0);
}

function renderSeats(view) {
  for (const [side, seat] of [["left", view.neighbors.left], ["right", view.neighbors.right]]) {
    const box = $(`seat-${side}`);
    box.replaceChildren();
    const thinking = !view.game_over && view.to_act.includes(seat);
    box.classList.toggle("active", thinking);

    const head = el("div", "seat-head");
    head.append(el("span", "seat-name", nameOf(seat)));
    if (view.dealer === seat) head.append(el("span", "chip", "Dealer"));
    box.append(head);
    if (view.targets) box.append(el("div", "seat-stats", `Target ${view.targets[seat]} · Won ${view.tricks_won[seat]}`));

    const backs = el("div", "backs");
    const count = cardsLeft(view, seat);
    for (let i = 0; i < count; i++) backs.append(el("span", "back"));
    backs.setAttribute("aria-label", `${count} cards`);
    box.append(backs);

    if (thinking) {
      const note = el("div", "thinking", "Thinking");
      note.append(el("span", "dots"));
      box.append(note);
    }
    box.append(el("div", "seat-side", side === "left" ? "Plays after you" : "Plays before you"));
  }
}

function phaseText(view) {
  if (view.game_over) return "Game over";
  const waiting = view.to_act.map(nameOf).join(", ");
  if (view.phase === "play") return `${waiting} to lead`;
  return PHASES[view.phase] ? `${capital(PHASES[view.phase])}…` : "";
}

function renderTrick(view) {
  const box = $("trick");
  box.replaceChildren();
  const live = view.current_trick.length > 0;
  const last = view.tricks.at(-1);
  const plays = live ? view.current_trick : last ? last.plays : [];
  const trickNo = live ? view.tricks.length + 1 : last?.trick;
  const position = { [view.neighbors.left]: "left", [view.neighbors.right]: "right", [view.seat]: "bottom" };

  for (const slotName of ["left", "right", "bottom"]) {
    const slot = el("div", `slot slot-${slotName}`);
    const play = plays.find((p) => position[p.seat] === slotName);
    if (play) {
      const card = cardEl(play.card);
      const key = `${view.hand_no}:${trickNo}:${play.seat}`;
      if (!state.seenTrickCards.has(key)) {
        card.classList.add("fresh");
        state.seenTrickCards.add(key);
      }
      if (!live && last.winner === play.seat) card.classList.add("winner");
      if (plays[0] === play) slot.append(el("span", "led", "Led"));
      slot.append(card);
    } else {
      slot.append(el("div", "card placeholder"));
    }
    box.append(slot);
  }

  let caption = phaseText(view);
  if (live) caption = `Trick ${trickNo}`;
  else if (last) caption = `Trick ${last.trick}: ${nameOf(last.winner)} won (${last.reason.split(": ")[1] ?? last.reason})`;
  box.append(el("div", "trick-caption", caption));
}

function promptText(space) {
  if (space.kind === "play") return `Your turn: ${space.note}`;
  if (space.kind === "give") {
    const s = space.k > 1 ? "s" : "";
    return `Choose ${space.k} unwanted card${s} to give to Seat ${space.context.to}. They must return their highest card of each suit you give.`;
  }
  if (space.kind === "discard") return `You're the dealer: choose ${space.k} cards to discard face down.`;
  if (space.kind === "trump") return "You're the dealer: name trumps.";
  return space.note || space.kind;
}

function renderPrompt(view) {
  const box = $("prompt");
  const space = view.action_space;
  box.classList.toggle("mine", Boolean(space));
  if (view.game_over) box.textContent = "";
  else if (space) box.textContent = promptText(space);
  else if (view.to_act.length) box.textContent = `Waiting for ${view.to_act.map(nameOf).join(", ")}: ${PHASES[view.phase] ?? view.phase}`;
  else box.textContent = "";
}

function renderMe(view) {
  const box = $("me-info");
  box.replaceChildren(el("span", "seat-name", `You · Seat ${view.seat}`));
  if (view.dealer === view.seat) box.append(el("span", "chip", "Dealer"));
  if (view.targets) box.append(el("span", "seat-stats", `Target ${view.targets[view.seat]} · Won ${view.tricks_won[view.seat]}`));
}

function renderHand(view) {
  const box = $("hand");
  const focused = box.contains(document.activeElement) ? document.activeElement.dataset.code : null;
  box.replaceChildren();
  const space = view.action_space;
  const choosingCards = Boolean(space) && space.kind !== "trump" && (space.type === "choose_one" || space.type === "choose_k");
  const legal = new Set(choosingCards ? space.options : []);
  for (const code of [...state.selected]) {
    if (!legal.has(code) || space.type !== "choose_k") state.selected.delete(code);
  }

  for (const suit of SUIT_ORDER) {
    const cards = view.my_hand.filter((code) => code[1] === suit);
    if (!cards.length) continue;
    const group = el("div", "suit-group");
    for (const code of cards) {
      const isLegal = legal.has(code);
      const card = cardEl(code, { button: true });
      card.dataset.code = code;
      card.disabled = !isLegal || state.busy;
      card.classList.toggle("legal", isLegal && !state.busy);
      card.classList.toggle("dim", choosingCards && !isLegal);
      if (space?.type === "choose_k") {
        card.classList.toggle("selected", state.selected.has(code));
        card.setAttribute("aria-pressed", String(state.selected.has(code)));
      }
      card.addEventListener("click", () => onCard(code));
      group.append(card);
    }
    box.append(group);
  }
  if (!view.my_hand.length) box.append(el("div", "empty", view.game_over ? "" : "No cards in hand"));
  if (focused) box.querySelector(`[data-code="${focused}"]:not(:disabled)`)?.focus();
}

function onCard(code) {
  const space = state.view.action_space;
  if (!space || state.busy) return;
  if (space.type === "choose_one") {
    submit(code);
    return;
  }
  if (state.selected.has(code)) state.selected.delete(code);
  else if (state.selected.size < space.k) state.selected.add(code);
  for (const card of $("hand").querySelectorAll("[data-code]")) {
    const selected = state.selected.has(card.dataset.code);
    card.classList.toggle("selected", selected);
    card.setAttribute("aria-pressed", String(selected));
  }
  renderActions(state.view);
}

function renderActions(view) {
  const box = $("actions");
  box.replaceChildren();
  const space = view.action_space;
  if (!space) return;
  if (space.kind === "trump") {
    for (const suit of space.options) {
      const info = SUITS[suit];
      const count = view.my_hand.filter((code) => code[1] === suit).length;
      const button = el("button", `suit-button ${info.red ? "red" : ""}`);
      button.type = "button";
      button.append(el("span", "symbol", info.symbol), el("span", "", `${capital(info.name)} · ${count} card${count === 1 ? "" : "s"}`));
      button.disabled = state.busy;
      button.addEventListener("click", () => submit(suit));
      box.append(button);
    }
  } else if (space.type === "choose_k") {
    const confirm = el("button", "primary", `${capital(space.kind)} ${state.selected.size}/${space.k}`);
    confirm.type = "button";
    confirm.disabled = state.selected.size !== space.k || state.busy;
    confirm.addEventListener("click", () => submit([...state.selected]));
    const clear = el("button", "ghost", "Clear");
    clear.type = "button";
    clear.disabled = state.selected.size === 0;
    clear.addEventListener("click", () => {
      state.selected.clear();
      renderHand(state.view);
      renderActions(state.view);
    });
    box.append(confirm, clear);
  }
}

function privateText(view, entry) {
  const cards = (codes) => codes.map(cardText).join(" ");
  switch (entry.type) {
    case "cards_given":
      return entry.from === view.seat ? `You gave ${cards(entry.cards)} to ${nameOf(entry.to)}` : `${nameOf(entry.from)} gave you ${cards(entry.cards)}`;
    case "cards_returned":
      return entry.from === view.seat ? `You returned ${cards(entry.cards)} to ${nameOf(entry.to)}` : `${nameOf(entry.from)} returned ${cards(entry.cards)} to you`;
    case "discarded":
      return `You discarded ${cards(entry.cards)}`;
    case "kitty_taken":
      return `You took the kitty: ${cards(entry.cards)}`;
    case "kitty_revealed":
      return entry.seat === view.seat
        ? `You showed ${nameOf(entry.to)} ${cards(entry.cards)} from the kitty`
        : `${nameOf(entry.seat)} showed you ${cards(entry.cards)} from the kitty`;
    default:
      return entry.type;
  }
}

function trickLine(trick) {
  const item = el("li");
  item.append(el("span", "num", `${trick.trick}.`));
  for (const play of trick.plays) {
    const span = el("span", `play ${play.seat === trick.winner ? "won" : ""}`);
    const suit = SUITS[play.card[1]];
    span.append(el("span", "who", nameOf(play.seat)), el("span", `mini ${suit.red ? "red" : ""}`, cardText(play.card)));
    item.append(span);
  }
  return item;
}

function renderHandPanel(view) {
  $("hand-panel-title").textContent = view.hand_no ? `Hand ${view.hand_no}` : "This hand";
  const lines = $("private");
  lines.replaceChildren();
  for (const entry of view.private) lines.append(el("p", "private-line", privateText(view, entry)));
  for (const trade of view.trades) {
    if (trade.giver !== view.seat && trade.receiver !== view.seat) {
      lines.append(el("p", "private-line muted", `${nameOf(trade.giver)} traded ${trade.count} card(s) with ${nameOf(trade.receiver)}`));
    }
  }
  const list = $("tricks");
  list.replaceChildren(...view.tricks.map(trickLine));
}

function renderPast(view) {
  const box = $("past");
  box.replaceChildren();
  if (!view.past_hands.length) {
    box.append(el("p", "muted private-line", "None yet"));
    return;
  }
  for (const hand of [...view.past_hands].reverse()) {
    const details = el("details");
    const result = hand.hand_result;
    const trump = hand.trump ? SUITS[hand.trump].symbol : "–";
    const summary = result
      ? result.tricks.map((t, seat) => `${nameOf(seat)} ${t}/${result.targets[seat]} (${signed(result.diffs[seat])})`).join(" · ")
      : "unfinished";
    details.append(el("summary", "", `Hand ${hand.hand_no} · trumps ${trump} · ${summary}`));
    for (const entry of hand.private) details.append(el("p", "private-line", privateText(view, entry)));
    const list = el("ol", "tricks");
    list.append(...hand.tricks.map(trickLine));
    details.append(list);
    box.append(details);
  }
}

function renderGameOver(view) {
  const box = $("game-over");
  if (!view.game_over || !view.result) {
    box.hidden = true;
    return;
  }
  const winners = view.result.winners;
  const title = winners.includes(view.seat) ? "You win!" : `${winners.map(nameOf).join(" & ")} win${winners.length > 1 ? "" : "s"}`;
  box.replaceChildren(
    el("h2", "", title),
    el("p", "", view.result.scores.map((score, seat) => `${nameOf(seat)} ${signed(score)}`).join(" · ")),
    el("p", "muted", "The agents' reasoning for this game is saved in their traces on the host."),
  );
  box.hidden = false;
}

// ---- small things ------------------------------------------------------------------------------------------------

function addLog(text) {
  const list = $("log");
  list.prepend(el("li", "", text));
  while (list.children.length > 80) list.lastChild.remove();
}

function toast(text, kind = "info", ms = 4000) {
  const node = $("toast");
  node.textContent = text;
  node.className = `toast show ${kind}`;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (node.className = "toast"), ms);
}

function showError(error) {
  toast(error?.message || String(error), "error", 6000);
}

$("rules-button").addEventListener("click", async () => {
  $("rules-dialog").showModal();
  if (state.game) $("rules-text").textContent = (await api("/rules").catch((e) => ({ text: e.message }))).text;
});

async function start() {
  try {
    const log = await api("/log");
    $("log").replaceChildren();
    for (const item of log) addLog(item.text);
    state.cursor = log.length ? log.at(-1).seq : -1;
    await refresh();
  } catch (error) {
    if ([401, 403, 404].includes(error.status)) {
      askForCredentials(`Couldn't join: ${error.message}`);
      return;
    }
    showError(error);
    return;
  }
  follow();
}

// A new link opened in this tab changes only the fragment, which doesn't reload the page: switch games explicitly.
window.addEventListener("hashchange", () => {
  if (readCredentials()) location.reload();
});

const credentials = readCredentials();
if (credentials) {
  Object.assign(state, credentials);
  start();
} else {
  askForCredentials();
}
