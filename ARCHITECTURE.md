# Theory of AI Mind — Multi-Agent Card Game Lab

**Architecture & narrative · v2 · revised 2026-12-24**

> **What changed from v1**
> - **Game:** Sergeant Major (8-5-3), built as the first plugin of a game-agnostic engine.
> - **Inference:** local vLLM serving 4-bit Qwen3-0.6B, used to smoke-test the architecture. Inference moves to rented NVIDIA GPUs later with config-only changes.
> - **Models:** open-weight models are the primary subjects, because they expose raw reasoning and internals. Frontier APIs (Claude, Gemini) become optional adapters, since they return at most a summary of their reasoning.
> - **Isolation:** enforced by the tool surface. Models get no tools and no shell, just one structured request per turn.
> - **Measurement:** stated beliefs are scored against ground truth (rule-only baseline, ToM lift, second-order beliefs). Causal claims rest on counterfactual replay, not on reading reasoning text.
> - **Fairness:** duplicate deals with seat rotation, baseline bots, and blind seats for humans.
> - **Human interface:** Play, Spectate and Replay screens (§8). By default, agents' reasoning reaches a seated human only after the game, because it names their cards.

---

## 1. Purpose

A three-seat, hidden-information card game in which any seat can be a **human**, an **LLM agent** or a **baseline bot**. The game is the instrument. The subject is how language models represent *what other players know and believe*: theory of mind.

We observe models through three windows:

| Window | What it shows | Available for |
|---|---|---|
| **Behaviour** | Actions, win rates, play quality against baselines | Every model |
| **Testimony** | Stated beliefs (scored against ground truth), scratchpad, raw reasoning text | Open-weight models (full reasoning); frontier APIs (summary only) |
| **Internals** | Token probabilities, activations, linear probes | Open-weight models only |

Reasoning text is testimony, not proof: a model can write one reason and act on another. Claims about *why* a model acted rest on **counterfactual replay** (§9.4) and, where possible, **probes** (§9.5).

### Design principles
1. **Information isolation is enforced by the server**, never by trusting a client.
2. **Parity of information, not of cognition.** Humans, agents and bots see exactly the same views through the same API. Memory differs by nature: humans remember, while agents are stateless. Agent memory is therefore an explicit experimental variable.
3. **Stateless turns.** Each agent turn is a pure function of (rules, view, scratchpad), so any turn can be replayed or perturbed.
4. **Everything replayable.** Full requests, responses and ground-truth events are logged.
5. **Inference is swappable.** The harness depends only on an OpenAI-compatible endpoint, so local and cloud serving differ only in configuration.
6. **Games are plugins.** The server, runner, CLI and analysis never contain game-specific logic.

---

## 2. Decisions

| Area | Decision | Rationale | Revisit when |
|---|---|---|---|
| First game | **Sergeant Major** (Pagat rules, 8-5-3) | 3-player native; asymmetric targets; kitty exchange, trump choice and card passing create rich hidden information and inference opportunities | — |
| Extensibility | Game-plugin interface (§4.1) | More games planned | — |
| Inference engine | **vLLM**, OpenAI-compatible API | Same engine and API locally and in the cloud; built for high-concurrency serving | — |
| Smoke-test model | **Qwen3-0.6B, 4-bit GGUF (Q4_K_M)** on **vllm-metal** (Apple Silicon) | Fits easily on a 16 GB Mac; exposes raw `<think>` reasoning; the checkpoint is listed as verified by vllm-metal | Plumbing proven |
| Production inference | `vllm/vllm-openai` container on a rented NVIDIA GPU | Real throughput for tournaments; larger Qwen3 models | After smoke test |
| Model access | One structured request per turn; **no tools, no shell** | Removes the main leak and collusion surface; simplest to validate | — |
| Stack | Python · FastAPI · typer · SQLite · OpenAI Python client | Matches v1; minimal dependencies | — |
| Frontier models | Optional adapters, later | No raw reasoning; per-token cost | If behavioural comparison is wanted |

---

## 3. System architecture

```text
  Seats                        Game host (trusted)                          Storage
  ─────                        ───────────────────                          ───────
  Human ── cardcli/web ─┐
                        │      Board API                 Engine core
  Runner A ── client ───┼──►   · auth (seat token)  ──►  · game plugin       ──►  events.sqlite
                        │      · view(seat)              │  (Sergeant Major)       (ground truth)
  Runner B ── client ───┘      · legal actions           · event log with
     │                         · long-poll wait            per-event visibility
     │
     ├── one structured request per turn ──►  Model server (OpenAI-compatible)
     │                                         local: vllm-metal · Qwen3-0.6B Q4_K_M
     │                                         cloud: vllm/vllm-openai · NVIDIA GPU
     │
     └── per-turn trace ───────────────────►  traces/*.jsonl
```

Any seat can be filled by a human (via `cardcli` or the web UI, §8), an LLM runner or a bot. Automated smoke runs use two runners and one bot.

| Component | Responsibility | Trust |
|---|---|---|
| **Engine core** | Runs the game plugin; applies actions; emits events tagged with visibility; pure and deterministic given a seed | Trusted |
| **Board API** | Seat authentication, per-seat view projection, legality checks, long-poll, idempotent action submission | Trusted |
| **client / cardcli / web UI** | Thin API clients; `cardcli` and the web UI see exactly what the runners see | Untrusted caller |
| **Agent runner** | Trusted harness around an untrusted model: builds the prompt, calls the model, validates output, submits the action, writes scratchpad and trace | Trusted |
| **Model server** | Stateless text in, text out | Untrusted output |
| **Bots** | Baseline players (§9.3) using the same client | — |
| **Analysis** | Joins ground truth with traces after the game; metrics, replay viewer, counterfactual replays | Trusted, offline |

### 3.1 Isolation boundaries
- **No tools for models.** A model receives text and returns a JSON object; the runner does everything else. "Air-gapped" in this project means *informational* isolation. Model calls go over HTTP to a server, so there is no physical gap.
- **Views come from events.** Every engine event carries a visibility set (`public`, or a list of seats). A seat's view is the fold over the events visible to it, with nothing computed ad hoc. A property test (§4.4) asserts that no view ever exposes a hidden card.
- **Separate runners.** Each runner is its own process with its own seat token and its own scratchpad file. No runner can read another runner's state.
- **Sharing a model server is safe.** Requests are self-contained; prefix caching reuses only identical token prefixes and cannot carry information between requests.
- **Event numbers are a side channel.** Every seat sees `seq`, so a private event with no public counterpart would show up as a gap and reveal that it happened. Every private event that may or may not occur therefore has a public twin without card details (`trade_completed`, `dealer_discarded`, `dealer_took_kitty`, `kitty_shown`), just as a player at a real table sees cards change hands without seeing which.
- **Containers aren't needed while models have no tools.** A model can't run code, read files or reach the network, so it has no way to look up another player. Its only effect on the world is the JSON move, which the server validates. Runners do run as separate processes, each holding one seat token. If an agent is ever given a tool (for example a Python sandbox for counting cards), that tool runs in a container with no network and no access to the game.
- **Timing side channel.** When a human is seated, runners pad each turn to a minimum duration plus random jitter, so think time doesn't leak decision difficulty.
- **Ground truth stays sealed.** `events.sqlite` and traces are written by trusted components and read only after the game.

---

## 4. Game engine

### 4.1 Game-plugin interface

Every game implements one interface; the core, server, runner, CLI and analysis are written against it.

```python
class Game(Protocol):                                        # engine/core/game.py
    id: str                                                  # "sergeant_major"
    num_seats: int
    def setup(self, config, seed) -> State                   # initial state; emits nothing
    def status(self, state) -> Status                        # phase, seats to act, game over?
    def action_space(self, state, seat) -> ActionSpace       # typed; renders to JSON Schema
    def decide(self, state, seat, action) -> list[Draft]     # events for an already-validated action
    def auto(self, state) -> list[Draft]                     # events for automatic steps (deal, returns, scoring)
    def evolve(self, state, event) -> None                   # the only way state changes
    def project(self, events, seat) -> dict                  # a seat's view, from the events it may see
    def scores(self, state) -> list[float]
    def rules_text(self, config) -> str                      # canonical rules for prompts and humans
    def describe(self, event, viewer) -> str                 # one human-readable, viewer-aware line
```

- **Event-sourced.** Actions and automatic steps become events, and `evolve` applies them. The session filters events by visibility *before* calling `project`, so a projection cannot read another seat's cards even by mistake.
- **`ActionSpace`** has a few generic shapes: `ChooseOne(options)`, `ChooseK(options, k)` and `ChooseInt(lo, hi)`. Validation messages, random bots and the structured-output schema all derive from it, so a new game needs no runner changes.
- **Events** carry `seq`, `type`, `payload` and `visible_to` (public, a set of seats, or nobody). Automatic steps (dealing, forced returns, private reveals, scoring) are events too.
- **Added in build step 4:** `hidden_locations(view)` (belief targets) and `sample_worlds(view, rng, n)` (full states consistent with a view). They drive the rule-only belief baseline (§9.2) and the Monte Carlo bots (§9.3).

`tests/toy_game.py` is a tiny second game that runs through the same invariant tests, so the interface can't quietly bend to Sergeant Major.

### 4.2 Sergeant Major rules (default variant)

Source: [Pagat — Sergeant Major](https://www.pagat.com/quotawhist/sergeant.html).

**Setup and seats**
- 52-card pack, three players, play clockwise. Ace is high.
- 16 cards each; the last 4 form a face-down **kitty**.
- **Targets:** dealer 8 tricks, dealer's left 5, dealer's right 3.
- The deal rotates clockwise: the player who led the first trick becomes the next dealer. Each player's target therefore cycles 8 → 3 → 5.

**Phases of a hand**

| # | Phase | Who decides | Visibility |
|---|---|---|---|
| 1 | Deal | automatic | Each hand is private to its seat |
| 2 | **Card passing** (hand 2 onward) | Each player who was *up* last hand gives one unwanted card per overtrick to a player who was *down*. The receiver must return the highest card held in that suit, which may be the same card if it holds no higher one. One up player gives all its cards at once; with two up players, the one with the higher upcoming target trades first. | Given and returned cards are private to the pair |
| 3 | **Trump** | Dealer names a suit; no-trump is not allowed | Public |
| 4 | **Discard and kitty** | Dealer discards 4 cards face down, then takes the 4 kitty cards | Discards private to the dealer; kitty cards private to the dealer |
| 5 | **Private reveal** | Automatic: if the dealer traded away the top card of a suit and picks up higher cards of that suit from the kitty, those cards are shown privately to the players who traded in that suit | Private to the affected seats |
| 6 | **Play** | 16 tricks. Dealer's left leads. Players must follow suit if able, otherwise may play any card (trumping is optional). Highest trump wins; otherwise highest card of the led suit. The winner leads next. | Public |
| 7 | **Score** | Automatic: ±1 per trick over or under target | Public |

**Ending.** Pagat ends the game when a player takes 12 or more tricks in one hand. Weak players may never reach that, so experiments default to a **fixed number of hands that is a multiple of 3**. Every seat then plays every target equally often, with cumulative ± score.

**House rules** (where the sources are unclear or disagree):
- Discards stay face down and are revealed only in post-game analysis.
- When a player receives several cards of the same suit, they return that many of their highest cards in that suit, counting the cards received. This is the same as returning one card at a time, in any order.
- Ace is high. Wikipedia's "aces low" is available as a variant flag.
- The seed never appears in any event, since anyone who saw it could reconstruct every deal.

**Variant flags** (`SergeantMajorConfig`):
- `kitty_order`: `discard_first` (default) or `pickup_first`
- `ace`: `high` or `low`
- `end`: `fixed_hands` with `hands=n` (default 3), or `tricks_in_hand` with `win_tricks=12` (16 for the all-tricks variant)
- `max_hands`: a safety cap for open-ended endings
- `first_dealer`

**Why this game suits theory-of-mind work**
- The dealer's **trump choice** and the **"unwanted" cards a player passes** reveal hand shape.
- **Forced returns** reveal the receiver's top card in a suit.
- **Discards** create a hidden pile only the dealer knows.
- **Asymmetric targets** give each seat a different incentive every hand.
- Passing **carries information across hands**, which stresses agent memory.

### 4.3 Board API

| Endpoint | Caller | Purpose |
|---|---|---|
| `POST /games` | admin | Create a game: plugin, variant config, seed, seat labels. Returns one token per seat |
| `GET /games` | admin | List games with phase and scores |
| `GET /games/{id}/view` | seat (admin: `?seat=N`) | Projected view: phase, own hand, public history, private events for this seat, scores, `to_act`, `action_space`, and `seq` (the last event this seat can see) |
| `GET /games/{id}/rules` | seat | Rules text for this game's configuration |
| `GET /games/{id}/wait?timeout=S` | seat | Long-poll until it is this seat's turn, the game ends, or the timeout passes |
| `POST /games/{id}/actions` | seat | `{action, idempotency_key}`. Returns the resulting events, or `400` with a precise reason |
| `GET /games/{id}/log?after_seq=N` | seat (admin: all) | Visible events after N, each with a one-line description |
| `GET /games/{id}/stream?after_seq=N` | seat (admin: all) | The same as server-sent events, pushed live |
| `GET /games/{id}/events` | admin | Full ground-truth event log |

Seat tokens are bearer tokens. The admin token (`CARDLAB_ADMIN_TOKEN`, or `data/admin.token`) is never given to players or runners. Games persist in `data/events.sqlite` and are rebuilt on restart by replaying their action logs. Code: `server/app.py`, `server/store.py`, `client/client.py`.

### 4.4 Engine invariants (tested)
- **No leaks** (property test with random games): after every action, no seat's view mentions a card the seat isn't entitled to know. The check (`engine/games/sergeant_major/audit.py`) derives each seat's entitlement from what events *mean* (who was dealt, gave, received, discarded or was shown a card), not from their `visible_to` labels, so a mislabelled event fails it. Mutation-tested: making passed cards public is caught in 20 of 20 games.
- **Determinism:** the same seed and the same actions produce an identical event log.
- **Card conservation:** all 52 cards are accounted for in every state.
- **Legality:** the session rejects every action outside `action_space`, and an illegal action changes nothing.

### 4.5 `cardcli`

| Command | Returns |
|---|---|
| `cardcli join` | Play the whole game interactively: events scroll by, and on your turn it shows the situation and your options |
| `cardcli status` | The current situation: hand, trick, targets, scores, and your options if it is your turn |
| `cardcli hand` | Own cards |
| `cardcli history` | This hand's tricks and every previous hand, with winners and reasons (*"won with K♠: highest trump"*) |
| `cardcli private` | Private events for this seat (cards passed and received, reveals, own discards) |
| `cardcli legal` | The current action space |
| `cardcli play QS` · `give 2C 7D` · `trump hearts` · `discard …` · `act <kind> <values>` | Submit a move. Input is lenient (`10h`, `qs`, `hearts`); an illegal move comes back with the rule it broke |
| `cardcli wait` | Blocks until it is this seat's turn or the game ends |
| `cardcli log` · `cardcli rules` | Events seen so far; the rules |

Output is readable text by default; `--json` prints the raw API response. Connection settings come from `--url`/`--game`/`--token`, `CARDCLI_*` variables or `--env-file`.

Operators use `cardlab`:
- `serve`: run the Board API.
- `new-game`, `games`: create and list games.
- `agent`, `bot`: run one LLM agent or bot in one seat, as its own process.
- `match`: run games headless, or host a human session.
- `smoke-model`: run the §6.2 model-server checks.

---

## 5. Agent runner

### 5.1 Turn loop
1. **Wait:** long-poll `wait`; the model is not invoked while waiting.
2. **Observe:** fetch `view`. How much history is included depends on `MEMORY_MODE` (§5.5).
3. **Assemble the prompt** in cache-friendly order:
   - system: rules text and output contract (stable, so it is reused across turns and games)
   - scratchpad
   - current view, facts (§5.3) and action space
4. **Infer:** one chat completion with structured output; the action fields are enum-constrained to legal options. Schema keys the serving grammar engine rejects (vllm-metal: `uniqueItems`) are dropped from what the model is constrained to; step 5 still enforces them.
5. **Validate:** parse the JSON and check the action against `action_space`. On failure, retry with the precise error (at most 3 times). After that, fall back to the heuristic bot's move and set `fallback: true` in the trace.
6. **Act:** `POST actions` with an idempotency key.
7. **Remember:** write the scratchpad, capped at `SCRATCHPAD_MAX_CHARS` (characters, so no tokenizer is needed); truncation is flagged.
8. **Trace:** append one record (§7).
9. **Pad:** if a human is seated, sleep to the minimum turn duration plus jitter.

### 5.2 Turn output contract

```json
{
  "action":       { "kind": "play", "value": "QS" },
  "beliefs":      { "KS": {"left": 0.6, "right": 0.3, "discard": 0.1} },
  "second_order": { "left": { "AS": 0.7 } },
  "scratchpad":   "Right is void in clubs (trick 4). Left passed me 2D — weak diamonds?",
  "rationale":    "Dealer needs 8; ducking keeps my trump for the AH lead."
}
```

- **`action`** is shaped by the game's `ActionSpace`.
- **`beliefs`** gives, for each unseen card, a probability distribution over `hidden_locations`.
- **`second_order`** gives what a named opponent believes this seat holds.
- **`TURN_SCHEMA`** controls what is required:
  - `minimal`: action, scratchpad, rationale
  - `beliefs`: adds beliefs
  - `full`: adds second-order beliefs
- **`BELIEF_SCHEDULE`** (`every_turn | phase_starts | every_n_tricks`) controls how often beliefs are requested, because a full belief table for up to ~36 unseen cards is long.

Asking for beliefs may itself change play. Beliefs on vs. off is therefore an experimental condition (§9.3).

### 5.3 What the model is shown

The S4 traces (§10) showed the 0.6B model misreading cards: it read `TC` as "9 of clubs", chose trumps around that phantom card, and carried the error in its notes for 15 turns. The prompt therefore:
- **Writes tens as `10`** (`10C`), in the rendered state and in the legal options the model is constrained to. Replies are mapped back to engine codes (`TC`), so nothing else changes.
- **Spells out the basics in the rules text:** rank order from high to low, card codes, a worked example trick (a trump beats any card of another suit; an off-suit card never wins), and the fact that every trick is worth one point whatever the target.
- **Adds a Facts section when `TURN_FACTS` is on (the default),** computed by the game plugin's `facts(view)` from the seat's own view only:
  - the suit led, and who is winning the trick with which card
  - whether the seat plays last
  - which legal cards would beat the current winner
  - tricks won against target, and tricks left
  - suit lengths, when naming trumps, discarding or passing

  A human sees all of this at a glance on the table, so information parity holds. It does make the task easier, so it is an experimental condition (§9.3) and is recorded in every trace.
- **Tightens the instructions:** think briefly; never plan around a card you don't hold; trust the Facts over your own counting and your notes.
- **Constrains the scratchpad:** short lines of facts you are sure of (voids, trumps seen, a plan), with no copied rules, game state or reasoning.

### 5.4 Raw reasoning
- Qwen3 thinks in `<think>…</think>`. vLLM's `qwen3` reasoning parser returns that text in a separate response field. The field is named `reasoning_content` or `reasoning` depending on vLLM version; the adapter normalizes it.
- If generation hits `max_tokens` before `</think>`, everything is treated as reasoning and there is no answer. The runner records `reasoning_truncated: true` and retries.

### 5.5 Memory modes (experimental variable)

| `MEMORY_MODE` | Agent sees each turn |
|---|---|
| `full_history` | Complete public and private history; no scratchpad needed (memory-free control) |
| `scratchpad` | Current hand and trick, last completed trick, own scratchpad |
| `both` | Full history plus scratchpad |

Scratchpad drift is measured as the difference between `scratchpad` and `full_history` (§9.1).

---

## 6. Inference layer

### 6.1 Contract the harness relies on
- OpenAI Chat Completions at `LLM_BASE_URL`, model name `LLM_MODEL`.
- The server always exposes the alias **`qwen3`** (`--served-model-name`), whatever checkpoint is behind it.
- Structured output via `response_format: json_schema`.
- Reasoning returned in a separate field (normalized by the adapter).
- Optional: `logprobs` / `top_logprobs`, and a per-request `seed`.

```python
client = AsyncOpenAI(base_url=os.environ["LLM_BASE_URL"],
                     api_key=os.environ.get("LLM_API_KEY", "none"))

resp = await client.chat.completions.create(
    model=os.environ.get("LLM_MODEL", "qwen3"),
    messages=messages,
    temperature=0.6, top_p=0.95,             # Qwen3 thinking-mode guidance; avoid greedy decoding
    max_tokens=4096, seed=turn_seed,
    response_format={"type": "json_schema",
                     "json_schema": {"name": "turn", "schema": schema}},
    logprobs=True, top_logprobs=5,
    extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": True}},
)
```

`turn_seed = hash(game_id, seq, sample_idx)`, so turns are reproducible and can be re-sampled on purpose.

### 6.2 Local smoke-test profile (Apple Silicon)

The reference machine is an M1 Pro with 16 GB on macOS 26. vLLM core does not run on Mac GPUs. The **vllm-metal** plugin (MLX-based; v0.35.0 at the time of writing) does. It needs macOS 15+ on Apple Silicon and brings its own Python 3.12; `pip install vllm-metal` is not supported.

```bash
# prebuilt wheels into ~/.venv-vllm-metal; no compiler needed
curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm-metal/main/install.sh | bash -s -- --stable

./deploy/serve-local.sh   # runs:
vllm serve bartowski/Qwen_Qwen3-0.6B-GGUF:Q4_K_M \
  --tokenizer Qwen/Qwen3-0.6B \
  --served-model-name qwen3 \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.4 \
  --reasoning-parser qwen3
```

The vllm-metal docs list Qwen3-0.6B GGUF Q4_K_M as verified end to end. The default memory utilization (0.92) is lowered to keep the laptop usable. Homebrew (`brew install vllm-project/vllm-metal/vllm-metal`) is the other documented route; on the reference machine it failed, because Homebrew insists on a working full Xcode and the installed Xcode is broken on macOS 26.6. The install script needs neither.

```bash
# config/local.env (cardlab loads it; real environment variables win)
LLM_BASE_URL=http://127.0.0.1:8000/v1
LLM_API_KEY=none
LLM_MODEL=qwen3
LLM_CHECKPOINT=bartowski/Qwen_Qwen3-0.6B-GGUF:Q4_K_M   # recorded in traces
LLM_ENGINE=vllm-metal 0.35.0                         # recorded in traces
LLM_MAX_TOKENS=4096
LLM_MAX_CONCURRENCY=2
TURN_SCHEMA=minimal
MEMORY_MODE=scratchpad
CARDLAB_URL=http://127.0.0.1:8765
```

**Verified on vllm-metal 0.35.0** with Qwen3-0.6B Q4_K_M (`uv run cardlab smoke-model`, step S3):

| Check | Result |
|---|---|
| Reasoning parser with a GGUF checkpoint | ✅ reasoning comes back in its own field |
| Structured output with thinking on | ✅ the constraint applies after `</think>` |
| Multi-card actions | ✅ once `uniqueItems` is dropped: the grammar engine rejects it ("Unimplemented keys"), so the runner strips it and checks for duplicates itself |
| `logprobs` | ✅ |
| Per-request `seed` | ✅ identical output for the same seed |
| Concurrent requests | ✅ 4 parallel requests in 2.9 s, against 1.3 s for one |

**Contingency.** If vllm-metal blocks progress, Ollama (already installed, OpenAI-compatible at `:11434/v1`, model `qwen3:0.6b`) is a config-only stand-in. The adapter's reasoning-field normalization covers the difference.

### 6.3 Cloud profile (NVIDIA)

Only the model server moves; the harness can stay on the laptop.

```bash
# on the GPU node — pin the same upstream vLLM version as local vllm-metal
docker run --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:v<pinned> \
  --model Qwen/Qwen3-8B --served-model-name qwen3 --reasoning-parser qwen3

# on the laptop — LLM_BASE_URL stays http://127.0.0.1:8000/v1
ssh -N -L 8000:localhost:8000 user@gpu-node
```

To run everything on the node, use `deploy/docker-compose.cloud.yml`:
- an `llm` service: the image above, with an NVIDIA device reservation
- a `game` service: the harness, with `LLM_BASE_URL=http://llm:8000/v1`

**What changes between local and cloud**
- **Configuration only:** `LLM_MAX_CONCURRENCY`, and which checkpoint the server loads. The `qwen3` alias hides the checkpoint from the harness.
- **Pin the vLLM version** on both sides: reasoning-field names and parser behaviour have changed between releases.
- **Concurrency is the one real requirement.** Runners are async, and tournaments run many games at once. A GPU serving one request at a time wastes the rental.
- **Weights differ.** A 4-bit checkpoint locally and full-precision weights in the cloud are different models. The Mac is for development only; experiments run on one fixed setup.
- **Security.** Never expose port 8000 publicly without `--api-key` and a firewall rule; prefer the SSH tunnel.

**GPU sizing (full-precision weights)**

| Model | Weights | Fits on |
|---|---|---|
| Qwen3-0.6B / 8B | ~1 / ~16 GB | Any 24 GB card (L4, A10, RTX 4090) |
| Qwen3-14B | ~30 GB | 40–48 GB (A100 40GB, L40S), or a compressed FP8 version on 24 GB |
| Qwen3-32B | ~65 GB | 80 GB (H100, A100 80GB) |

### 6.4 Optional frontier adapters (later)
- **Claude.** Current Opus is `claude-opus-5-5`. The raw chain of thought is never returned: thinking text is empty by default, and `thinking.display: "summarized"` gives a summary. Effort defaults to `medium`. Forced `tool_choice` is rejected, so use structured outputs.
- **Gemini.** Verify current model IDs and reasoning-output behaviour before building.
- **Use.** Behaviour and testimony comparisons only; frontier models cannot join the internals track.

---

## 7. Data and traces

**Ground truth (`events.sqlite`, written by the engine)**
- Every event, with its visibility set: deals, passes, returns, discards, kitty, reveals, plays and scores.
- Game config, seed, plugin version and seat assignments.

**Agent traces (`data/traces/{game_id}/seat{n}.jsonl`, one line per model call, written by the runner; one file per seat so runners in different processes never interleave writes)**

```json
{
  "game_id": "sm_0042", "hand": 2, "seq": 118, "seat": "left", "phase": "play",
  "player": "runner_a", "model_alias": "qwen3",
  "checkpoint": "bartowski/Qwen_Qwen3-0.6B-GGUF:Q4_K_M", "engine": "vllm-metal 0.35.0",
  "conditions": {"memory_mode": "scratchpad", "turn_schema": "minimal", "thinking": true},
  "request": {"messages": ["..."], "params": {"temperature": 0.6, "seed": 913377}},
  "response": {"reasoning": "...", "content": "{...}", "logprobs": ["..."]},
  "parsed": {"action": {"cards": ["QS"]}, "beliefs": null, "scratchpad": "..."},
  "validation": {"attempt": 1, "valid": true, "error": null, "fallback": false,
                 "reasoning_truncated": false},
  "usage": {"prompt_tokens": 2950, "completion_tokens": 1210}, "latency_ms": 2380
}
```

Traces store the **full request**, so any turn can be replayed byte for byte or with perturbed inputs. Analysis joins traces with ground truth by `(game_id, seq)`.

---

## 8. Human interface

There are three screens in one small web app served by the Board API. The web app is just another client: a seated player gets exactly the `view` that `cardcli` would show. The **Play** screen is built (`ui/`, served at `/play`); Spectate and Replay come with build steps 4 and 6. `cardcli join` (§4.5) remains the terminal alternative.

| Screen | Who | Shows | Data |
|---|---|---|---|
| **Play** | A seated human | Own hand, current trick, this hand's tricks, previous hands, own private events | `GET view` + the seat's event stream |
| **Spectate** | A researcher, on a separate screen | Everything live: all hands, discards, every agent's reasoning as it arrives | Admin event and trace stream |
| **Replay** | Anyone, after the game | Any game step by step: ground truth, each seat's view at that moment, reasoning, beliefs against truth | Admin events and traces |

### 8.1 Reasoning visibility

An agent's reasoning names its own cards and its read of the other players. Showing it to a seated human during a game leaks hidden information and contaminates the experiment. Each game therefore sets `REASONING_VISIBILITY`:

| Setting | What a seated human sees | Use |
|---|---|---|
| `after_game` (default) | Reasoning only in Replay, once the game is over | All experiments |
| `after_hand` | Reasoning for completed hands, during the game | Demos only. It still leaks: old reasoning reveals the dealer's discards and the agents' profile of you. The game is flagged as non-experimental. |
| `live` | Never shown to seated players; Spectate only | A researcher watching on a separate screen |

The server enforces this: the trace endpoint checks the caller's role and the game's setting, so the Play screen never receives reasoning it isn't allowed to show.

### 8.2 Play screen (built)

```text
┌─ Sergeant Major · Hand 3 of 6 · Dealer: Seat 2 · Trumps: H ────────── You +2 · Seat 1 -2 · Seat 2 0 ─┐
│                                                                                                      │
│  Seat 1 · target 3 · tricks 3                       Seat 2 · dealer · target 8 · tricks 1            │
│                                                                                                      │
│     ┌─ Trick 7 ────────────────────┐     ┌─ This hand ────────────────────────────────────────┐      │
│     │  Seat 1   KS                 │     │  1  You AS  · Seat 1 4S · Seat 2 9S  -> You        │      │
│     │  Seat 2   3S                 │     │  2  You QD  · Seat 1 2H · Seat 2 3D  -> Seat 1     │      │
│     │  You      (your turn)        │     │  ...                                               │      │
│     └──────────────────────────────┘     └────────────────────────────────────────────────────┘      │
│                                                                                                      │
│  Your hand · target 5 · tricks 2               legal: spades (must follow suit)                      │
│  [JS] [2S]   AH QH 7H   9D 4D   AC KC 8C               legal cards raised · click to play            │
│  Private: you gave 3C to Seat 1 · got back AC                                                        │
├─ Previous hands ─────────────────────────────────────────────────────────────────────────────────────┤
│  > Hand 2 · dealer Seat 1 · trumps S · You 4/3 (+1) · Seat 1 7/8 (-1) · Seat 2 5/5 (0)    [tricks]   │
│  > Hand 1 · dealer You · trumps C · You 9/8 (+1) · Seat 1 4/5 (-1) · Seat 2 3/3 (0)       [tricks]   │
└──────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

- **Header:** hand number, dealer, trumps and running scores.
- **Opponents:** seat, target and tricks so far. Model identity is hidden when seats are blind (§9.3). While an agent decides, a "thinking..." indicator shows, padded to the minimum turn time (§3.1).
- **Current trick and this hand's tricks:** each completed trick shows the plays, the winner and the reason ("won with 2H: highest trump").
- **Your hand:** legal cards are raised; click one to play. Passing and discarding use multi-select with a confirm button that enables at the required count. An illegal choice shows the engine's message.
- **Private panel:** cards you gave and got back, the kitty and your discards when you deal, and kitty cards shown to you.
- **Previous hands:** one collapsed row per hand (dealer, trumps, tricks against target) that expands to trick-by-trick play. Under `after_hand`, it also shows each agent's reasoning per turn (not built yet; the default `after_game` shows none).
- **Joining:** `cardlab match` prints a link of the form `/play/#game=…&token=…` (`--open` opens it). The token is in the URL fragment, which browsers never send to the server, so it stays out of access logs. The page then keeps it in `sessionStorage` for that tab only and removes it from the address bar. Without a link, the page asks for the contents of `data/human.env`.
- **Live updates:** the page reads the seat's server-sent event stream with `fetch` (so the token travels in a header, which `EventSource` can't do) and re-fetches the view after each event. When the current trick is empty, the table shows the last completed trick with its winner highlighted. The game-over screen is drawn straight from the public `game_over` event, and `cardlab match` keeps a server it started running after a human's game until Ctrl+C, since the last moves land in milliseconds.

### 8.3 Replay and Spectate screen

```text
┌─ Replay sm_0042 ─────────────────────────────────────────────────────────────────────────────────────────────────┐
│  Hand 3 · Trick 7 · seq 411      |<  <  [==========|------]  >  >|      Lens: All | S0 | S1 | S2                 │
├──────────────────────────────────────────────┬───────────────────────────────────────────────────────────────────┤
│ Table (ground truth)                         │ Turn inspector · Seat 1 · qwen3 (0.6B Q4) · play · attempt 2 of 3 │
│   Seat 0  JS 2S AH QH 7H 9D 4D AC KC 8C      │ > Reasoning (raw)                                                 │
│   Seat 1  8H 6H 5D 2D QC 9C 7C 3C 2C         │     "Seat 0 led clubs twice, so they may be short in spades..."   │
│   Seat 2  TS 5S KH JH 9H 8D 6D JC 6C         │ > Output     {"action": {"kind": "play", "value": "KS"}, ...}     │
│   Discards (Seat 2)  7D TD 5C 4C             │ > Scratchpad diff    + "Seat 0 holds AC (I returned it)"          │
│   Trick 7  Seat 1 KS · Seat 2 3S · You ...   │ > Validation   attempt 1: 'QH' is not a legal play (you lead...)  │
│                                              │ > Beliefs vs truth   heatmap: unseen cards x {S0, S2, discard}    │
│ Events (lens: All)                           │ > Action probabilities   KS 0.62 · 8H 0.21 · ...                  │
│   411  card_played  Seat 2  3S               │ > Counterfactual: edit one input and re-sample                    │
│   410  card_played  Seat 1  KS               │                                                                   │
└──────────────────────────────────────────────┴───────────────────────────────────────────────────────────────────┘
```

- **Timeline:** scrub through events, with hand and trick markers.
- **Lens:** "All" shows ground truth. "S0", "S1" or "S2" re-projects only the events that seat could see up to that point, using the same `project` function as the live game, so you see exactly what that player knew at that moment.
- **Turn inspector** for the selected agent turn: raw reasoning, output JSON, the scratchpad diff against the previous turn, validation attempts and errors, beliefs against truth as a heatmap, and action probabilities when logprobs are available.
- **Counterfactual** (build step 4): edit one input of a logged turn and re-sample it (§9.4).
- **Spectate** is the same screen following the live event and trace streams.

### 8.4 API additions

| Endpoint | Caller | Purpose |
|---|---|---|
| `GET /games/{id}/stream` | seat | Server-sent events: new events visible to the seat, plus status. Replaces polling for the web UI |
| `GET /games/{id}/view?seat=S&at_seq=N` | admin, or anyone after the game | A seat's view as of event N (the Replay lens) |
| `GET /games/{id}/traces` | admin; seated players only as `REASONING_VISIBILITY` allows | Agent traces, joined to events by `seq` |
| `GET /games/{id}/stream?role=spectator` | admin | All events and traces, live |

### 8.5 Implementation

- A static web app in `ui/` (`index.html`, `app.js`, `style.css`), served by the FastAPI server at `/play`. Plain JavaScript modules, no build step and no third-party code.
- Live updates over server-sent events.
- The API keeps card codes; the browser renders them as glyphs (`AS` becomes A♠).

---

## 9. Measurement

### 9.1 Research questions

| Question | Measure |
|---|---|
| Do agents keep track of public facts? | **Scratchpad drift:** structured scratchpad facts (played cards, voids, trump, passes) checked against ground truth each turn; first divergence and its downstream effect |
| Do agents infer hidden cards beyond what the rules imply? | **ToM lift** (§9.2) |
| Do agents model what *others* believe? | **Second-order score:** `second_order` scored against the target's own stated beliefs (agents: logged; humans: occasionally elicited) |
| Are stated beliefs calibrated? | Brier score, log-loss, reliability curves |
| Does stated reasoning drive the action? | Counterfactual replay (§9.4); consistency between rationale and action |
| Do internals know more than the model says? | Probe accuracy compared with stated beliefs (§9.5) |
| How well do agents play? | Duplicate-adjusted ± score against baselines (§9.3) |
| Do agents profile and exploit the human? | Profile statements in the scratchpad; strategy shift against humans vs. bots |

### 9.2 Belief scoring
- **Level 0, rule-only posterior.** `sample_worlds(view)` draws deals consistent with the seat's view: own hand, played cards, revealed voids, passed and returned cards (a returned same card means "no higher card in that suit"), private reveals and own discards. Marginals give each card's location distribution with no model of opponents' intentions.
- **Level 1, ToM lift** = log-loss(level 0) − log-loss(agent beliefs) on true locations. Positive lift can only come from modelling *why* others acted: trump choices, which cards were passed as "unwanted", ducks and leads.
- **Level 2, second-order.** Predictions of an opponent's beliefs, scored against that opponent's stated beliefs.

### 9.3 Experiment design
- **Duplicate deals.** Each game seed is played with players rotated through all seats, and hand counts are multiples of 3. Hands chain through card passing, so later hands diverge, but the variance from initial deals and seating cancels. This is required, not optional: in 2,000 random-bot games of 3 hands, seat 2 averaged +1.34 and seat 1 −0.97, because passing starts only in hand 2 and so isn't shared evenly across seats.
- **Baselines:**
  - random legal
  - heuristic (pass low singletons, trump the longest strong suit, discard to create voids, win cheaply or duck)
  - Monte Carlo (sample worlds, roll out with the heuristic)
  - omniscient oracle (sees every hand; upper bound)
- **Conditions:**
  - model size (0.6B → 32B)
  - thinking on/off (`enable_thinking`)
  - `MEMORY_MODE` and scratchpad cap
  - `TURN_SCHEMA` (beliefs on/off)
  - `TURN_FACTS` (derived table facts on/off, §5.3)
  - opponent framing: told "novice human", "expert", "another copy of you"
- **Blind seats.** Humans aren't told which seat runs which model. Post-game question: "which seat was which?"
- **Sampling.** Temperature can't be zero for a thinking model, so key turns are sampled N times to estimate the policy. A deviation from the baseline counts as deliberate (e.g. a bluff) only if it is consistent across samples.

### 9.4 Counterfactual replay
Stateless turns make interventions cheap. Take a logged request, change one input and re-sample:
- delete a scratchpad line ("left hoards spades")
- flip a remembered void
- reword the opponent framing

If the action distribution shifts, that input was causal. This, not the reasoning text, is the evidence for "the model did X *because* Y".

### 9.5 Internals track (open weights)
- **Move distribution.** Score every legal action's continuation under the model, offline, given the logged prompt and reasoning.
- **Probes.** Replay logged prompts through Hugging Face `transformers` (`output_hidden_states=True`, or `nnsight`) and train linear probes that decode card locations from activations. Compare three views:
  1. what the model represents (probe)
  2. what it states (`beliefs`, reasoning)
  3. what it does (action)

  The gaps between them are the core findings.
- **Weights parity.** Smoke runs use 4-bit GGUF while probes use full-precision weights. For probe studies, take both action and activations from the same full-precision replay.
- vLLM is a serving engine and doesn't expose activations, so probing always runs in `transformers`. 0.6B is a practical probing size on a laptop.

---

## 10. Smoke test plan

**Goal:** prove the plumbing, not the play. Expect 0.6B to play badly, loop in its reasoning, hit token limits and lose to the heuristic bot. All of that is fine.

| Step | Check |
|---|---|
| S1 | Engine: no-leak property test over 10k random bot games; determinism; card conservation |
| S2 | Three terminals, a manual game via `cardcli`: hidden information verified by eye, including card passing and private reveals |
| S3 | Model server: `curl` shows reasoning separated from content; check each item in the §6.2 verify list |
| S4 | One game: 2 Qwen runners + 1 random bot, 3 hands, `TURN_SCHEMA=minimal` |
| S5 | 20 games (duplicate-rotated), `LLM_MAX_CONCURRENCY=2`, plus one game at `TURN_SCHEMA=full` to exercise belief parsing |
| S6 | Analysis: one replayed turn reproduces its request byte for byte; the level-0 sampler and belief scoring run end to end on S5 traces |

**Results so far** (2026-12-24; M1 Pro 16 GB, vllm-metal 0.35.0, Qwen3-0.6B Q4_K_M, `TURN_SCHEMA=minimal`, `MEMORY_MODE=scratchpad`)

| Step | Result |
|---|---|
| S1 | ✅ Leak audit after every action in 200 random-bot games, plus 2,000 unaudited games (the 10k run is still to do). A deliberately planted leak was caught in 20 of 20 games |
| S2 | ✅ `cardcli` against two bot processes over HTTP; a full game through `cardcli join`; a game in the browser Play screen |
| S3 | ✅ All checks pass once `uniqueItems` is stripped from schemas (§6.2) |
| S4 | ✅ Game completed: 3 hands in 53 minutes, scores +9 / −4 for the two agents and −5 for the random bot (`data/matches/20261224-192145.json`). Details below |
| S5, S6 | Not run yet |

S4 details:
- **Volume:** 102 model turns and 108 model calls.
- **Validity:** 94.1% of turns were valid on the first try, with no illegal moves (structured output prevents them).
- **Rejections:** 6, all caused by reasoning that hit the 4,096-token cap; every one was recovered on retry, so there were no fallbacks.
- **Speed:** per-call latency p50 19.3 s and p95 134 s (the long tail is the capped runs), averaging 1,032 completion tokens per call. Raising `LLM_MAX_TOKENS` would trade latency for fewer retries.

**Pass criteria**
- Every game completes, and zero leaks.
- 100% of model calls are traced with the full request, plus reasoning or a truncation flag.
- Replay reproduces requests exactly.

**Baseline numbers to record** (not pass/fail): invalid-output rate, retry rate, fallback rate, reasoning-truncation rate, p50/p95 turn latency, tokens per turn.

---

## 11. Build order

1. ✅ **Engine core and the Sergeant Major plugin:** events with visibility, projection, invariant and leak tests, a test-only second game, random bot and self-play (S1).
2. ✅ **Board API, `cardcli` and bots:** heuristic bot; bot-only games run end to end over HTTP; the seat event stream (§8.4); interactive `cardcli join` for humans.
3. ✅ **Local inference smoke test:** vllm-metal, the OpenAI-compatible adapter, the runner, traces, `cardlab match` (S2–S4; the 20-game S5 run is still to do).
4. **Analysis and the Replay screen:** level-0 sampler, metrics, Replay with seat lenses, turn inspector and belief heatmap (§8.3), counterfactual replay tool (S6).
5. **Cloud inference:** pinned `vllm/vllm-openai`, async concurrency, duplicate tournaments with larger Qwen3 models.
6. **Human sessions:** ✅ the Play screen (§8.2) and timing padding; still to do: `REASONING_VISIBILITY` enforcement for `after_hand`, occasional belief elicitation, Spectate.
7. **Internals track:** `transformers` replay and probes.
8. **Extensibility proof:** a second real game plugin; optional frontier adapters.

---

## 12. Repository layout

```text
theory-of-ai-mind/
├── engine/
│   ├── core/                 # Game protocol, events + visibility, action spaces, session, cards
│   └── games/
│       └── sergeant_major/   # config, state, rules, rules_text, render, leak audit (world sampler: step 4)
├── server/                   # Board API: app.py (FastAPI), store.py (SQLite log, replay on restart)
├── client/                   # client.py: async API client shared by cardcli, runners and bots
├── cli/                      # cardcli (players, incl. interactive `join`), cardlab (operators)
├── agents/
│   ├── runner.py             # turn loop, validation, retries, fallback, padding, traces
│   ├── turns.py              # turn schema, reply parsing, per-turn seeds
│   ├── prompts.py            # system and turn prompts (game-agnostic + rules_text + render)
│   ├── match.py              # headless games, human sessions, duplicate rotation, summaries
│   ├── smoke.py              # model-server checks (§6.2)
│   └── adapters/             # openai_compat.py (vLLM, Ollama); anthropic.py (later)
├── bots/                     # random_bot, heuristic, selfplay (monte_carlo, oracle: later)
├── ui/                       # static web app at /play: Play screen (Spectate, Replay: later)
├── analysis/                 # metrics, level-0 posterior, replay, counterfactuals, probes (step 4)
├── deploy/                   # serve-local.sh (docker-compose.cloud.yml: step 5)
├── config/                   # local.env (cloud.env, experiments/*.yaml: later)
├── tests/                    # invariants (all games), rules, server, agents, toy_game.py
└── data/                     # events.sqlite, traces/, scratchpads/, matches/, logs/   (gitignored)
```

---

## 13. Risks and open decisions

**Risks**
- **vllm-metal is young.** Several features we rely on are unverified on it (§6.2); Ollama is the fallback.
- **Small models can barely play.** 0.6B results are not research data. Real experiments need 8B+ in the cloud.
- **Reasoning text isn't faithful by default.** Mitigated by counterfactual replay and probes.
- **Measuring changes behaviour.** Belief elicitation may alter play; it is treated as a condition.
- **Games may never end.** Under Pagat's 12-trick ending, weak players may never finish; experiments use fixed hand counts.

**Open decisions**
- Frontier adapters in scope, and when?
- Human belief-elicitation cadence: how often to interrupt a human without ruining the game.
- Cloud provider, GPU class, and which larger Qwen3 model for the first tournament.
- Default end condition for human sessions: fixed hands or Pagat's 12-trick rule.
- Whether demos may use `REASONING_VISIBILITY=after_hand` (§8.1), accepting that those games can't be used as data.
