# Patches

Five patches against **llama.cpp `5cdadfc326163ed1fa66cf609fb1761f7928900c`** (2026-10-14, "ggml-cpu : size set_rows conversion buffer for all threads (#30454)"). They touch disjoint files, so they apply in any order. `scripts/setup.sh` fetches that commit and applies them; it skips patches that are already applied.

| Patch | Lines | Purpose | Details |
|---|---|---|---|
| `0001-moe-hot-tier` | ~830 | hot-expert tier + GPU/CPU split of MoE layers | [Architecture](../docs/ARCHITECTURE.md#0001-the-hot-tier-llama-moe-hot) |
| `0002-scheduler-overlap` | ~140 | batched downloads, early launch of the GPU split | [Architecture](../docs/ARCHITECTURE.md#0002-scheduler) |
| `0003-cpu-skip-minus-one` | ~40 | CPU skips expert id -1 | [Architecture](../docs/ARCHITECTURE.md#0003-and-0004-skipping--1) |
| `0004-vulkan-moltenvk-amd` | ~440 | GPU skip of -1, flash attention on Apple+AMD, int8 dot switch | [Architecture](../docs/ARCHITECTURE.md#0004-the-rest-of-the-vulkan-patch), [FA](../docs/FLASH-ATTENTION.md) |
| `0005-cli-extra-buffer-types` | ~20 | `-ot` accepts `CPU_REPACK` etc. | [Field guide §9](../docs/FIELD-GUIDE.md#9-a-repacked-cpu-layout-does-not-help-moe-experts-here) |

## Changing llama.cpp

Edit inside `llama.cpp/`, rebuild, test, then regenerate the patches (it diffs against the pinned commit using a temporary index, so your git state is untouched, and warns if a changed file is not covered):

```bash
scripts/export-patch.sh
```

## Moving to a newer llama.cpp

Change `PIN` in `scripts/setup.sh`, run `SKIP_BUILD=1 LLAMA_DIR=/tmp/try scripts/setup.sh`, fix conflicts in `/tmp/try`, and run `LLAMA_DIR=/tmp/try scripts/export-patch.sh`.

## Upstreaming

Candidates, roughly in order of how self-contained they are: the Vulkan `-1` skip (0004), `-ot` extra buffer types (0005), CPU `-1` skip (0003). The hot tier (0001) touches graph building and would need discussion first; llama.cpp's contribution rules ask for prior discussion on changes of that size.
