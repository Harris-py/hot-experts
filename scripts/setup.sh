#!/usr/bin/env bash
# One-shot setup: pinned llama.cpp + our patches + Vulkan build + helper tools.
#   scripts/setup.sh                 full build (15-30 min on a 2019 MacBook)
#   SKIP_BUILD=1 scripts/setup.sh    only fetch + patch (fast, good for checking)
#   LLAMA_DIR=/path scripts/setup.sh use a different checkout location
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$ROOT/llama.cpp}"
PIN=5cdadfc326163ed1fa66cf609fb1761f7928900c   # llama.cpp commit the patches apply to (2026-10-14)

echo "==> dependencies"
missing=()
for p in cmake molten-vk vulkan-headers vulkan-loader shaderc; do
  brew list --versions "$p" >/dev/null 2>&1 || missing+=("$p")
done
if [ ${#missing[@]} -gt 0 ] && [ -z "${SKIP_BUILD:-}" ]; then
  echo "missing Homebrew packages: ${missing[*]}"; echo "  brew install ${missing[*]}"; exit 1
fi

echo "==> llama.cpp @ ${PIN:0:7}"
if [ ! -d "$LLAMA_DIR/.git" ]; then
  git init -q "$LLAMA_DIR"
  git -C "$LLAMA_DIR" remote add origin https://github.com/ggml-org/llama.cpp.git
  git -C "$LLAMA_DIR" fetch -q --depth 1 origin "$PIN"
  git -C "$LLAMA_DIR" checkout -q FETCH_HEAD
fi

echo "==> patches"
for p in "$ROOT"/patches/*.patch; do
  if git -C "$LLAMA_DIR" apply --check "$p" 2>/dev/null; then
    git -C "$LLAMA_DIR" apply "$p"; echo "  applied  $(basename "$p")"
  elif git -C "$LLAMA_DIR" apply --check -R "$p" 2>/dev/null; then
    echo "  already  $(basename "$p")"
  else
    echo "  CONFLICT $(basename "$p") (is $LLAMA_DIR at ${PIN:0:7}?)"; exit 1
  fi
done
[ -n "${SKIP_BUILD:-}" ] && { echo "SKIP_BUILD set, stopping here."; exit 0; }

echo "==> build llama.cpp (Vulkan via MoltenVK, Metal off)"
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build-vk" -DGGML_METAL=OFF -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$LLAMA_DIR/build-vk" -j"$(sysctl -n hw.ncpu)" \
  --target llama-cli llama-completion llama-server llama-bench llama-perplexity test-backend-ops

echo "==> helper tools"
L="$LLAMA_DIR"; RP="-Wl,-rpath,$L/build-vk/bin"
clang++ -std=c++17 -O2 "$ROOT/tools/moe-profile/moe-profile.cpp" -I"$L/include" -I"$L/ggml/include" \
  -L"$L/build-vk/bin" -lllama -lggml -lggml-base $RP -o "$ROOT/tools/moe-profile/moe-profile"
clang++ -std=c++17 -O2 "$ROOT/bench/test-mmid-mask.cpp" -I"$L/ggml/include" \
  -L"$L/build-vk/bin" -lggml -lggml-base -lggml-cpu $RP -o "$ROOT/bench/test-mmid-mask"
VH="$(brew --prefix vulkan-headers)/include"; VL="$(brew --prefix vulkan-loader)/lib"
for t in vkprobe sgprobe; do
  clang++ -std=c++17 "$ROOT/bench/$t.cpp" -I"$VH" -L"$VL" -lvulkan -Wl,-rpath,"$VL" -o "$ROOT/bench/$t"
done
echo "done. next: scripts/fetch-models.sh scripts/models/lfm2-8b.txt"
