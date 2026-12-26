# Theory of AI Mind

A three-seat, hidden-information card game lab for studying how language models model other players' knowledge.
The first game is Sergeant Major (8-5-3). See [ARCHITECTURE.md](ARCHITECTURE.md) for the design.

**Status:** build steps 1–3 are done: the engine, the Board API with `cardcli`, baseline bots, and LLM agents on a
local model server, plus the browser Play screen from step 6. Next: analysis and the Replay screen (step 4).

## Setup

```bash
uv sync                                   # Python 3.12, project + dev dependencies
uv run pytest                             # all tests (no model server needed)

# Local model server (Apple Silicon): install vllm-metal once, then start it
curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm-metal/main/install.sh | bash -s -- --stable
./deploy/serve-local.sh                   # Qwen3-0.6B, 4-bit, at http://127.0.0.1:8000/v1
uv run cardlab smoke-model                # check reasoning, structured output, logprobs, seeds, concurrency
```

Settings live in `config/local.env`; environment variables override them.

## Play against two AI agents

With the model server running:

```bash
uv run cardlab match --seats human,llm,llm --hands 3 --open
```

`cardlab match` starts the Board API if none is running, creates the game, runs one agent per `llm` seat, and prints
a link to the Play screen (`--open` opens it in your browser). Click a card to play it; to pass or discard, select
cards and confirm; as dealer, pick trumps from the suit buttons. When the game ends, the page stays up with the result
until you press Ctrl+C in the terminal running `cardlab match`. The agents' reasoning is not shown during play; it is
in `data/traces/<game>/` afterwards.

Prefer the terminal? Run `uv run cardcli join --env-file data/human.env` in a second terminal instead.

The Play screen is served by the Board API at `/play`, so a server started before you pulled this change won't have
it: stop it (`pkill -f "cardlab serve"`) and let `cardlab match` start a fresh one.

## Other runs

```bash
uv run cardlab match --seats llm,llm,bot:random --games 6 --rotate --seed 1   # headless, duplicate-rotated
uv run python -m bots.selfplay --games 200 --audit                           # bots only, leak check every move
uv run cardlab serve                                                         # just the Board API
```
