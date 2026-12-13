#!/usr/bin/env bash
set -euo pipefail

# Start an OpenAI-compatible local endpoint for resolve_llm_labels.py.
# Run this from the vLLM environment on a GPU host.
MODEL_PATH="${MODEL_PATH:-/hbt_share02/202610/ob/ob_ppl_env_data/audio_pipeline_optimized/Pipeline_github_v3_Merge/models/qwen3.6-35b-a3b}"
SERVED_MODEL="${SERVED_MODEL:-qwen3.6-35b-a3b}"
PORT="${PORT:-18770}"
VLLM_BIN="${VLLM_BIN:-/opt/conda/envs/vllm_35vl/bin/vllm}"

exec "$VLLM_BIN" serve "$MODEL_PATH" \
  --served-model-name "$SERVED_MODEL" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE:-4}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.9}" \
  --max-model-len "${MAX_MODEL_LEN:-8192}" \
  --enable-prefix-caching \
  --enforce-eager
