#!/usr/bin/env bash
# Regenerate patches/ from the working tree of llama.cpp/ (diff against the pinned commit).
# Run this after changing anything inside llama.cpp/, then commit patches/.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
L="${LLAMA_DIR:-$ROOT/llama.cpp}"
PIN=$(grep -oE '[0-9a-f]{40}' "$ROOT/scripts/setup.sh" | head -1)
IDX=$(mktemp -u); trap 'rm -f "$IDX"' EXIT
export GIT_INDEX_FILE="$IDX"                       # temporary index: your repo state is untouched
git -C "$L" read-tree "$PIN"
git -C "$L" add -A -- . ':!.switchboard'           # honours llama.cpp's .gitignore (build dirs)
mkdir -p "$ROOT/patches"; rm -f "$ROOT"/patches/*.patch
emit() { n=$1; shift; git -C "$L" diff --cached --binary "$PIN" -- "$@" > "$ROOT/patches/$n.patch"; }
emit 0001-moe-hot-tier         src/llama-moe-hot.h src/llama-moe-hot.cpp src/llama-graph.cpp src/llama-graph.h \
                               src/llama-context.cpp src/llama-context.h src/CMakeLists.txt
emit 0002-scheduler-overlap    ggml/src/ggml-backend.cpp
emit 0003-cpu-skip-minus-one   ggml/src/ggml-cpu
emit 0004-vulkan-moltenvk-amd  ggml/src/ggml-vulkan
emit 0005-cli-extra-buffer-types common/arg.cpp
covered=$(cat "$ROOT"/patches/*.patch | grep -E '^diff --git' | awk '{print $4}' | sed 's|^b/||' | sort -u)
changed=$(git -C "$L" diff --cached --name-only "$PIN" | sort -u)
extra=$(comm -13 <(echo "$covered") <(echo "$changed") || true)
[ -n "$extra" ] && { echo "WARNING: changed files not in any patch:"; echo "$extra"; }
for f in "$ROOT"/patches/*.patch; do printf '%6d lines  %s\n' "$(wc -l < "$f")" "$(basename "$f")"; done
