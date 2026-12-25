"""Prompt assembly. Order is cache-friendly: the system prompt is identical for every seat and turn of a game; the
scratchpad and the current view come last (ARCHITECTURE.md §5.1)."""

from __future__ import annotations

from typing import Any

from agents.config import AgentConfig

SYSTEM = """You are an expert card player. You hold one seat in a three-player game against two opponents.
Each turn you receive the game as seen from your seat, your private notes, and the decision you must make.

{rules}

How to answer:
- Think it through first, then reply with one JSON object and nothing else.
- "rationale": one or two sentences on why you chose this move.
- "action": {{"kind": ..., "value": ...}} using only the legal options you are given; when you must choose several
  cards, "value" is a list.
{scratchpad}{beliefs}
Your notes and your reasoning are private: the other players never see them."""

SCRATCHPAD = """- "scratchpad": your private notes for future turns. They replace the old notes, so keep everything that still
  matters: cards already played, who has run out of which suit, what the trump choice and passed cards suggest
  about other hands. Stay under {max_chars} characters.
"""

BELIEFS = """- "beliefs": for every card you cannot see and that has not been played, where you think it is, as
  probabilities that add up to 1, e.g. {{"QS": {{"seat 0": 0.6, "seat 2": 0.3, "discard": 0.1}}}}.
"""

SECOND_ORDER = """- "second_order": for each opponent, what you think they believe about your cards, e.g.
  {{"seat 2": {{"AS": 0.7}}}}.
"""

SHAPES = {
    "choose_one": "exactly one of the options",
    "choose_k": "a list of exactly {k} different options",
    "choose_int": "a whole number from {lo} to {hi}",
}


def uses_scratchpad(config: AgentConfig) -> bool:
    return config.memory_mode in ("scratchpad", "both")


def history_for(config: AgentConfig) -> str:
    return "recent" if config.memory_mode == "scratchpad" else "full"


def system_prompt(rules: str, config: AgentConfig) -> str:
    beliefs = ""
    if config.turn_schema in ("beliefs", "full"):
        beliefs += BELIEFS
    if config.turn_schema == "full":
        beliefs += SECOND_ORDER
    scratchpad = SCRATCHPAD.format(max_chars=config.scratchpad_max_chars) if uses_scratchpad(config) else ""
    return SYSTEM.format(rules=rules.strip(), scratchpad=scratchpad, beliefs=beliefs)


def turn_prompt(state_text: str, scratchpad: str, space: dict[str, Any], config: AgentConfig) -> str:
    parts = ["## Game state", state_text, ""]
    if uses_scratchpad(config):
        parts += ["## Your private notes (scratchpad)", scratchpad.strip() or "(empty)", ""]
    shape = SHAPES[space["type"]].format(**space)
    parts += [
        "## Your decision",
        f'Make a "{space["kind"]}" action: {shape}.',
        f"Legal options: {', '.join(space['options'])}" if "options" in space else "",
        f"Rule: {space['note']}" if space.get("note") else "",
        "",
        "Reply with the JSON object only.",
    ]
    return "\n".join(p for p in parts if p is not None)


def retry_prompt(error: str) -> str:
    return f"Your previous reply was rejected: {error}. Reply again with one JSON object, using only the legal options."
