"""Agent configuration from environment variables (ARCHITECTURE.md §6). Local and cloud differ only here."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

TURN_SCHEMAS = ("minimal", "beliefs", "full")
MEMORY_MODES = ("full_history", "scratchpad", "both")

ENV_NAMES = {
    "base_url": "LLM_BASE_URL",
    "api_key": "LLM_API_KEY",
    "model": "LLM_MODEL",
    "checkpoint": "LLM_CHECKPOINT",
    "engine": "LLM_ENGINE",
    "temperature": "LLM_TEMPERATURE",
    "top_p": "LLM_TOP_P",
    "top_k": "LLM_TOP_K",
    "max_tokens": "LLM_MAX_TOKENS",
    "enable_thinking": "LLM_ENABLE_THINKING",
    "structured_output": "LLM_STRUCTURED_OUTPUT",
    "logprobs": "LLM_LOGPROBS",
    "top_logprobs": "LLM_TOP_LOGPROBS",
    "request_timeout": "LLM_REQUEST_TIMEOUT",
    "turn_schema": "TURN_SCHEMA",
    "turn_facts": "TURN_FACTS",
    "memory_mode": "MEMORY_MODE",
    "scratchpad_max_chars": "SCRATCHPAD_MAX_CHARS",
    "max_attempts": "MAX_ATTEMPTS",
    "min_turn_seconds": "MIN_TURN_SECONDS",
    "turn_jitter_seconds": "TURN_JITTER_SECONDS",
}


@dataclass(frozen=True)
class AgentConfig:
    base_url: str = "http://127.0.0.1:8000/v1"
    api_key: str = "none"
    model: str = "qwen3"  # the server-side alias (--served-model-name), whatever checkpoint is behind it
    checkpoint: str = ""  # recorded in traces only
    engine: str = ""  # recorded in traces only
    temperature: float = 0.6  # Qwen3 thinking-mode guidance; avoid greedy decoding
    top_p: float = 0.95
    top_k: int = 20
    max_tokens: int = 4096
    enable_thinking: bool = True
    structured_output: bool = True
    logprobs: bool = False
    top_logprobs: int = 5
    request_timeout: float = 300.0
    turn_schema: str = "minimal"
    turn_facts: bool = True  # facts derived from the seat's own view (who is winning the trick, ...); a condition
    memory_mode: str = "scratchpad"
    scratchpad_max_chars: int = 2000
    max_attempts: int = 3
    min_turn_seconds: float = 0.0  # set when a human is seated, so think time doesn't leak difficulty
    turn_jitter_seconds: float = 0.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, **overrides: Any) -> AgentConfig:
        env = os.environ if env is None else env
        values: dict[str, Any] = {}
        types = {f.name: f.type for f in fields(cls)}
        for name, var in ENV_NAMES.items():
            if var in env and env[var] != "":
                values[name] = _parse(env[var], types[name])
        config = replace(cls(), **values, **overrides)
        config.check()
        return config

    def check(self) -> None:
        if self.turn_schema not in TURN_SCHEMAS:
            raise ValueError(f"TURN_SCHEMA must be one of {TURN_SCHEMAS}")
        if self.memory_mode not in MEMORY_MODES:
            raise ValueError(f"MEMORY_MODE must be one of {MEMORY_MODES}")
        if self.max_attempts < 1:
            raise ValueError("MAX_ATTEMPTS must be at least 1")


def _parse(raw: str, kind: Any) -> Any:
    kind = kind if isinstance(kind, str) else kind.__name__
    if kind == "bool":
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if kind == "int":
        return int(raw)
    if kind == "float":
        return float(raw)
    return raw


def load_env_file(path: str | Path) -> None:
    """Load KEY=VALUE lines into os.environ without overriding variables that are already set."""
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())
