#!/usr/bin/env bash
# Full regression + benchmark suite for the hot-expert engine. Usage: run-all.sh <model.gguf> <profile.json> <full-gpu-ot-regex> [tag]
set -u
M=$1; PROF=$2; OT_SPLIT=$3; TAG=${4:-run}
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; L=$ROOT/llama.cpp; B=$ROOT/bench; OUT=$B/suite/$TAG-$(date +%Y%m%d-%H%M).md
export GGML_VK_VISIBLE_DEVICES=0 VK_ICD_FILENAMES=$(brew --prefix molten-vk)/etc/vulkan/icd.d/MoltenVK_icd.json
S(){ sed 's/\x1b\[[0-9;]*m//g'; }
log(){ echo "$@" | tee -a $OUT; }
log "# Suite $TAG $(date)"; log "model $M"; log "profile $PROF"
if [ -z "${SKIP_TESTS:-}" ]; then
log "## 1. CPU -1 skip test"; $B/test-mmid-mask 2>&1 | grep -E "FAIL|OK" | awk '{s[$NF]++} END {for (k in s) print k, s[k]}' | tee -a $OUT
log "## 2. Vulkan MUL_MAT_ID vs CPU"; $L/build-vk/bin/test-backend-ops -o MUL_MAT_ID -b Vulkan0 2>&1 | S | grep -E "tests passed" | tee -a $OUT
fi
bench(){ local name=$1; shift; local r=$(cd $L && ./build-vk/bin/llama-bench -m $M -fa 0 -lm none -p 512 -n 128 -r 3 --poll 0 "$@" 2>&1 | grep -aoE "(pp512|tg128) +\| +[0-9.]+ ± [0-9.]+" | tr '\n' ' '); log "| $name | $r |"; }
log "## 3. Speed"; log "| setup | result |"; log "|---|---|"
bench "all experts CPU" -ngl 99 -t 4 -ot exps=CPU
bench "plain layer split" -ngl 99 -t 4 -ot "$OT_SPLIT"
LLAMA_MOE_HOT_PROFILE=$PROF bench "layer split + hot tier" -ngl 99 -t 4 -ot "$OT_SPLIT"
if [ -n "${AUTO_PROF:-}" ]; then LLAMA_MOE_HOT_PROFILE=$AUTO_PROF bench "auto plan (plan-split.py)" -ngl 99 -t 4 -ot "$AUTO_OT"; fi
log "## 4. Perplexity (40x512, held-out tail of docs)"
ppl(){ local name=$1; shift; local r=$(cd $L && ./build-vk/bin/llama-perplexity -m $M -fa off -ngl 99 --poll 0 -t 4 -c 512 --chunks 40 -f $ROOT/data/ppl-text.txt "$@" 2>&1 | grep -aoE "PPL = [0-9.]+ \+/- [0-9.]+"); log "| $name | $r |"; }
ppl "plain layer split" -ot "$OT_SPLIT"
LLAMA_MOE_HOT_PROFILE=$PROF ppl "layer split + hot tier" -ot "$OT_SPLIT"
log "done $(date)"
