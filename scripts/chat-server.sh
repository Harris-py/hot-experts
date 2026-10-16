#!/usr/bin/env bash
# Long-chat server for LFM2.5-24B-A2B on the 4 GB Radeon Pro 5300M (OpenAI-compatible API + web UI).
#   scripts/chat-server.sh                 then open http://127.0.0.1:8080
# Memory budget (4 GB VRAM): 6 MoE layers fully on the GPU + 0.64 GB KV cache (32K tokens) + small compute buffer (-ub 64).
# Flags that matter here: -fa off (flash attention is slower on this GPU), --no-op-offload (don't upload all experts for
# short chat messages), --poll 0 and -t 4 (best CPU settings measured), --jinja (chat template / tool calls).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export GGML_VK_VISIBLE_DEVICES=0 VK_ICD_FILENAMES="$(brew --prefix molten-vk)/etc/vulkan/icd.d/MoltenVK_icd.json"
cd "$ROOT/llama.cpp" && exec ./build-vk/bin/llama-server \
  -m "${MODEL:-../models/lfm2.5-24b-a2b/LFM2.5-24B-A2B-QAD-Q4_0.gguf}" --alias lfm2.5-24b \
  -fa off -ngl 99 -ot 'blk\.([89]|[1-3][0-9])\.ffn_.*_exps=CPU' --no-op-offload -ub 64 --poll 0 -t 4 \
  -c "${CTX:-32768}" -np 1 --jinja --host 127.0.0.1 --port "${PORT:-8080}" "$@"
