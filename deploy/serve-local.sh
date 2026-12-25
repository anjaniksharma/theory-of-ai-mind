#!/usr/bin/env bash
# Local model server for the smoke test (ARCHITECTURE.md §6.2): Qwen3-0.6B, 4-bit GGUF, on vllm-metal.
# Install vllm-metal first (see the doc); it lives in ~/.venv-vllm-metal by default.
set -euo pipefail

VLLM="${VLLM_BIN:-$HOME/.venv-vllm-metal/bin/vllm}"

exec "$VLLM" serve "${LLM_CHECKPOINT:-bartowski/Qwen_Qwen3-0.6B-GGUF:Q4_K_M}" \
  --tokenizer "${LLM_TOKENIZER:-Qwen/Qwen3-0.6B}" \
  --served-model-name "${LLM_MODEL:-qwen3}" \
  --host 127.0.0.1 --port "${LLM_PORT:-8000}" \
  --max-model-len "${LLM_MAX_MODEL_LEN:-8192}" \
  --gpu-memory-utilization "${LLM_GPU_MEMORY_UTILIZATION:-0.4}" \
  --reasoning-parser qwen3 \
  "$@"
