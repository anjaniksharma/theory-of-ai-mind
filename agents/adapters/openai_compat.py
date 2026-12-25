"""Adapter for any OpenAI-compatible chat endpoint: vLLM (local vllm-metal or cloud CUDA), Ollama, and so on."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import openai
from openai import AsyncOpenAI

from agents.config import AgentConfig
from agents.turns import split_reasoning


@dataclass
class ModelReply:
    content: str | None
    reasoning: str | None
    finish_reason: str | None
    latency_ms: int
    usage: dict[str, Any] = field(default_factory=dict)
    logprobs: Any = None
    error: str | None = None


class OpenAICompatAdapter:
    def __init__(self, config: AgentConfig, client: AsyncOpenAI | None = None):
        self.config = config
        self.client = client or AsyncOpenAI(
            base_url=config.base_url, api_key=config.api_key, timeout=config.request_timeout, max_retries=1
        )

    def params(self, messages: list[dict[str, str]], schema: dict[str, Any], seed: int) -> dict[str, Any]:
        """Everything sent to the model, so traces can replay the request exactly."""
        c = self.config
        params: dict[str, Any] = {
            "model": c.model,
            "messages": messages,
            "temperature": c.temperature,
            "top_p": c.top_p,
            "max_tokens": c.max_tokens,
            "seed": seed,
            "extra_body": {"top_k": c.top_k, "chat_template_kwargs": {"enable_thinking": c.enable_thinking}},
        }
        if c.structured_output:
            params["response_format"] = {"type": "json_schema", "json_schema": {"name": "turn", "schema": schema}}
        if c.logprobs:
            params["logprobs"] = True
            params["top_logprobs"] = c.top_logprobs
        return params

    async def complete(self, params: dict[str, Any]) -> ModelReply:
        started = time.perf_counter()
        try:
            response = await self.client.chat.completions.create(**params)
        except openai.APIError as exc:
            return ModelReply(None, None, None, _ms(started), error=f"{type(exc).__name__}: {exc}")
        choice = response.choices[0]
        message = choice.message
        extra = message.model_extra or {}
        reasoning = extra.get("reasoning_content") or extra.get("reasoning")
        reasoning, content = split_reasoning(message.content, reasoning)
        return ModelReply(
            content=content,
            reasoning=reasoning,
            finish_reason=choice.finish_reason,
            latency_ms=_ms(started),
            usage=response.usage.model_dump() if response.usage else {},
            logprobs=choice.logprobs.model_dump() if choice.logprobs else None,
        )


def _ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
