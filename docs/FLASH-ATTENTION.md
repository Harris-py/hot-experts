# Flash attention on the Radeon Pro 5300M under MoltenVK

**Short version:** flash attention (FA) was never broken on this GPU; stock llama.cpp deliberately switches it off for AMD GPUs on macOS. With a newer MoltenVK that switch can be partly undone safely. FA then runs and is correct, but at long context it is currently *slower* than no FA on this GPU, so the practical advice is still `-fa off`.

## What we observed

1. `test-backend-ops -o FLASH_ATTN_EXT` reports **all 5,332 cases "not supported"** on the 5300M, while the Intel UHD 630 in the same Mac, same MoltenVK, runs them ([EXP-001](../research/experiments/EXP-001.md), [log](../research/logs/fa-test-1.log)). So the block is a capability check, not MoltenVK as a whole.
2. An earlier session note said an FA pipeline "fails to create" with `ErrorInitializationFailed`. We could not reproduce that after the change below; treat it as unconfirmed.

## Why it was off

In `ggml-vulkan.cpp`, `supports_op` for `FLASH_ATTN_EXT` requires `subgroup_shuffle && subgroup_vote`, and device initialization forces `subgroup_shuffle = false` for AMD GPUs on Apple (a workaround for subgroup bugs on MoltenVK+AMD; related upstream reports: llama.cpp #15846, #20029, #20104; MoltenVK #1553, #2750). The device itself reports basic, vote, arithmetic, ballot, shuffle, shuffle-relative, clustered and quad subgroup operations as supported, with subgroup size 32 (`bench/sgprobe.cpp` prints this).

Our review of the upstream threads (done with OpenAI Codex, not independently verified by us) points to a width mismatch: older MoltenVK reported 64 lanes for AMD GPUs while Metal ran 32, breaking shuffles that cross the 32-lane boundary. MoltenVK PR #2755 changed AMD subgroup reporting to 32 and is part of 1.4.2, the version installed here.

## The fix (patch `0004`)

- A new device flag `fa_shuffle_apple_amd` lets **FA only** use subgroup shuffle on Apple+AMD; every other operation keeps the old workaround.
- FA is allowed only when both head sizes are **multiples of 32** (64, 96, 128, 256, ...).
- Why: we forced shuffle on everywhere and ran the full suite. **4,759 of 5,321 cases passed.** All 562 failures were head sizes 40, 72 and 80 with f16/f32 K/V (quantized K/V at 72 passed). With the head-size guard: **4,647 of 4,647 pass**; the odd sizes are reported as unsupported and fall back.
- `GGML_VK_DISABLE_FA_SHUFFLE=1` restores stock behaviour.

## Performance, honestly

Llama-3.2-3B Q4_K_M, `llama-bench` (a CPU speed-limit mismatch affects the last two rows):

| Test | no FA | FA |
|---|---|---|
| generation, short context | 44.6 | **47.5** |
| prompt, 512 tokens | **341** | 249 |
| prompt at 8K depth | **80** (limit 100%) | 23 (limit 46%) |
| generation at 8K depth | **18.1** (limit 100%) | 14.5 (limit 46%) |

llama.cpp's AMD FA tuning (a deliberately large unused shared-memory buffer to limit occupancy, forced subgroup sizes) targets native drivers. Two switches (`GGML_VK_FA_NO_OCCUPANCY_LIMIT`, `GGML_VK_FA_DISABLE_SUBGROUPS`) were added to test whether that tuning hurts under MoltenVK; **that comparison was not completed**.

## Why bother: long context and the KV cache

- Without FA, attention cost grows with the square of the context: on the 3B model prompt speed halves for every doubling (130 → 112 → 62 → 31 tokens/s from 1K to 16K).
- A **quantized KV cache (q8_0/q4_0) requires FA** in llama.cpp. That would halve the cache (LFM2.5 uses ~20 KB per token in f16, 2.6 GB at 131K) and free VRAM for experts.
- For long *chats* the problem is smaller than for long *prompts*: the server keeps the history cached, so each message only reads the new tokens.

## Contingency

OpenAI Codex also designed a shuffle-free FA shader (shared-memory reductions replacing `subgroupShuffleXor` and `subgroupAll`, selected by an `FA_NO_SUBGROUP_SHUFFLE` define). It was validated as SPIR-V but never needed, because enabling shuffle for multiples of 32 passed every test. It is the fallback if a future MoltenVK regresses.

## Open

1. Finish the tuning comparison on a cool machine.
2. Check quality and speed of the q8_0 KV cache.
3. Context ladder on LFM2.5: 32K → 64K → 131K (prompt speed, generation speed, correctness at each).
4. Upstream: the guarded enablement could be proposed to llama.cpp once the tuning gap is understood.
