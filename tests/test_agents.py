"""Agent runner, prompts and turn parsing, using a scripted fake model (no model server needed)."""

import asyncio
import json

import httpx

from agents.adapters.openai_compat import ModelReply
from agents.config import AgentConfig
from agents.match import play_match, seats_for_game, summarize
from agents.prompts import system_prompt, turn_prompt
from agents.turns import display_space, parse_turn, split_reasoning, turn_schema
from engine.core import ChooseK, ChooseOne
from server.app import create_app

ADMIN = "test-admin-token"


class FakeModel:
    """Answers with the first legal option, except when the script says to misbehave."""

    def __init__(self, misbehave=lambda call: None):
        self.calls = []
        self.misbehave = misbehave

    def params(self, messages, schema, seed):
        return {"model": "fake", "messages": messages, "schema": schema, "seed": seed}

    async def complete(self, params):
        self.calls.append(params)
        action_schema = params["schema"]["properties"]["action"]["properties"]
        kind, value_schema = action_schema["kind"]["const"], action_schema["value"]
        value = value_schema["enum"][0] if "enum" in value_schema else value_schema["items"]["enum"][: value_schema["minItems"]]
        mode = self.misbehave(len(self.calls))
        if mode == "garbage":
            content = "I would play my best card."
        else:
            content = json.dumps({
                "rationale": "first legal option",
                "action": {"kind": kind, "value": "ZZ" if mode == "illegal" else value},
                "scratchpad": f"note {len(self.calls)}",
            })
        return ModelReply(content=content, reasoning="<reasoning>", finish_reason="stop", latency_ms=1,
                          usage={"completion_tokens": 7})


def run_match(tmp_path, model, seats=("llm", "bot:random", "bot:random"), games=1):
    app = create_app(tmp_path, admin_token=ADMIN)
    transport = httpx.ASGITransport(app=app)
    results = asyncio.run(play_match(
        base_url="http://board", admin_token=ADMIN, seats=seats, games=games, config={"hands": 3},
        agent_config=AgentConfig(), data_dir=tmp_path, seed=7, transport=transport,
        model_factory=lambda config: model, log=lambda message: None,
    ))
    return results, summarize(results, tmp_path / "traces")


def traces(tmp_path, results):
    path = tmp_path / "traces" / results[0]["game_id"] / "seat0.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_runner_plays_a_full_game_and_traces_every_call(tmp_path):
    model = FakeModel()
    results, summary = run_match(tmp_path, model)
    records = traces(tmp_path, results)
    assert results[0]["reason"] == "fixed_hands"
    assert summary["model_calls"] == len(records) == len(model.calls) and summary["fallbacks"] == 0
    first = records[0]
    assert first["request"]["messages"][0]["role"] == "system" and first["response"]["reasoning"] == "<reasoning>"
    assert first["validation"] == {"attempt": 1, "valid": True, "error": None, "fallback": False,
                                   "reasoning_truncated": False, "scratchpad_truncated": False}
    # The scratchpad written on one turn is what the model sees on the next.
    assert "note 1" in model.calls[1]["messages"][1]["content"]
    assert (tmp_path / "scratchpads" / results[0]["game_id"] / "seat0.md").read_text() == f"note {len(model.calls)}"


def test_rejected_replies_are_retried_with_the_reason(tmp_path):
    model = FakeModel(misbehave=lambda call: {1: "garbage", 2: "illegal"}.get(call))
    results, summary = run_match(tmp_path, model)
    records = traces(tmp_path, results)
    assert [r["validation"]["attempt"] for r in records[:3]] == [1, 2, 3]
    assert records[0]["validation"]["error"] == "the reply was not a JSON object"
    assert "'ZZ' is not a legal" in records[1]["validation"]["error"]
    assert "rejected" in model.calls[1]["messages"][-1]["content"]
    assert records[2]["validation"]["valid"] and summary["fallbacks"] == 0


def test_heuristic_fallback_after_three_bad_replies(tmp_path):
    results, summary = run_match(tmp_path, FakeModel(misbehave=lambda call: "garbage"))
    assert results[0]["reason"] == "fixed_hands"
    assert summary["fallbacks"] == summary["model_turns"] and summary["invalid_output_rate"] == 1.0


def test_duplicate_format_rotates_players_through_seats():
    seats = ["llm", "bot:random", "bot:heuristic"]
    assert [seats_for_game(seats, i, rotate=True) for i in range(3)] == [
        ["llm", "bot:random", "bot:heuristic"],
        ["bot:heuristic", "llm", "bot:random"],
        ["bot:random", "bot:heuristic", "llm"],
    ]


def test_turn_schema_and_lenient_parsing():
    space = ChooseOne("play", ("QS", "2S"), note="must follow suit: spades led")
    schema = turn_schema(space, "minimal")
    assert schema["required"] == ["rationale", "action", "scratchpad"]
    assert "beliefs" in turn_schema(space, "beliefs")["properties"]
    assert "uniqueItems" not in json.dumps(turn_schema(ChooseK("discard", ("2C", "3C", "4C"), 2), "minimal"))

    _, action, error = parse_turn('{"action": {"value": "qs"}}', space)  # kind filled in, case fixed
    assert error is None and action.value == "QS"
    _, action, error = parse_turn('Sure! {"action": {"kind": "play", "value": "AH"}}', space)
    assert action is None and "must follow suit" in error
    assert parse_turn("no json here", space)[2] == "the reply was not a JSON object"


def test_reasoning_left_in_content_is_split_out():
    assert split_reasoning("<think>count spades</think>{\"a\": 1}", None) == ("count spades", '{"a": 1}')
    assert split_reasoning("<think>still thinking when", None) == ("still thinking when", None)
    assert split_reasoning('{"a": 1}', "parsed already") == ("parsed already", '{"a": 1}')


def test_prompts_keep_the_system_prompt_seat_independent():
    config = AgentConfig()
    system = system_prompt("RULES TEXT", config)
    assert "RULES TEXT" in system and "seat 1" not in system and '"scratchpad"' in system and "Facts" in system
    space = ChooseK("give", ("2C", "7D", "AS"), 2, note="give 2 unwanted card(s) to seat 1").to_dict()
    prompt = turn_prompt("STATE", ["You lead this trick."], "my notes", space, config)
    assert "my notes" in prompt and "exactly 2 different options" in prompt and "2C, 7D, AS" in prompt
    assert "## Facts\n- You lead this trick." in prompt
    full_history = AgentConfig(memory_mode="full_history")
    assert "scratchpad" not in turn_prompt("STATE", [], "my notes", space, full_history)
    assert '"scratchpad"' not in system_prompt("RULES", full_history)
    no_facts = AgentConfig(turn_facts=False)
    assert "Facts" not in system_prompt("RULES", no_facts)
    assert "## Facts" not in turn_prompt("STATE", ["You lead this trick."], "", space, no_facts)


def test_tens_are_shown_as_10_and_mapped_back():
    space = ChooseOne("play", ("TC", "9C"))
    shown = display_space(space)
    assert shown.options == ("10C", "9C")
    assert turn_schema(shown, "minimal")["properties"]["action"]["properties"]["value"]["enum"] == ["10C", "9C"]
    _, action, error = parse_turn('{"action": {"kind": "play", "value": "10C"}}', space)
    assert error is None and action.value == "TC"


def test_agent_config_from_environment():
    config = AgentConfig.from_env({"LLM_MODEL": "qwen3-8b", "LLM_ENABLE_THINKING": "false", "LLM_MAX_TOKENS": "512",
                                   "MEMORY_MODE": "both"})
    assert (config.model, config.enable_thinking, config.max_tokens, config.memory_mode) == ("qwen3-8b", False, 512, "both")
