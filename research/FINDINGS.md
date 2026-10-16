# Findings: claims and the evidence behind them
Status: **verified** = raw log saved · **provisional** = numbers only from notes, rerun needed · **open** = not tested yet

## F1: No long-context corruption up to 16K with -fa 0 (provisional)
Llama-3.2-3B Q4_K_M on the 5300M: perplexity 11.67 → 9.98 → 5.85 → 3.93 at 1K/4K/8K/16K. It falls steadily, with no gibberish.
- Evidence: EXP-005 (verified), EXP-002–004 (notes only)
- Gaps: no CPU reference at the same contexts; one model; one dataset (llama.cpp docs, not standard)

## F2: Flash attention is unavailable on the 5300M because the backend reports it unsupported (verified)
All 5332 FLASH_ATTN_EXT test cases are "not supported" on Vulkan0. The Intel UHD 630 on the same Mac/MoltenVK runs FA cases OK.
- Evidence: EXP-001
- Meaning: the block is a device-capability check, not MoltenVK as a whole. Earlier notes said "shader won't compile". The log doesn't show that.

## F3: Without FA, prompt speed roughly halves per context doubling (provisional)
~130 → ~112 → ~62 → ~31 tok/s at 1K → 16K. That fits O(n²) attention.
- Evidence: EXP-002–005
- Gap: no profiler breakdown separating attention cost from memory paging

## F4: Over-subscribing 4 GB VRAM at 16K didn't make speed collapse (verified, one run)
llama.cpp warned that the run wouldn't fit, but it completed at ~31 tok/s prompt processing, not the 0.6 tok/s reported elsewhere.
- Evidence: EXP-005
- Gap: peak VRAM use not measured

## Open questions
- Which capability check rejects FA on RDNA1/MoltenVK? (→ possible upstream fix)
- Does 8-bit KV cache make 16K fit? (needs FA for the V cache)
- 30B MoE (Qwen3-30B-A3B) speed with experts in RAM vs. a hot-expert cache on the GPU

---
## Added 2026-10-16

## F5: Hot-expert caching beats the best stock layout when routing is concentrated (provisional)
LFM2-8B-A1B: 2.5 GB of hot experts serve 86% of held-out expert calls. 12 full-GPU layers + 0.75 GB hot tier = 30.5 tokens/s vs 26.0 for the best plain layer split; perplexity 11.444 vs 11.427 (40 x 512 tokens).
- Evidence: EXP-007 (run output; perplexity and summary reports in `bench/suite/`)
- Gaps: one machine, throttling; single-model; the 3-run benchmark feeds random tokens (real-text runs agree)

## F6: With flat routing the tier only ties a plain split (provisional)
LFM2.5-24B-A2B: 3 GB of hot experts serve 44%; stock best split 13.9-14.3 vs ours 13.7 tokens/s. The CPU reading cold experts is the limit.
- Evidence: EXP-011 (run output)

## F7: llama.cpp's built-in LRU expert cache loses to a static tier here (provisional)
7.1 / 11.5 / 17.2 tokens/s at 1 / 2 / 2.8 GB vs 25.0 for a plain split. Uploading experts over PCIe through MoltenVK costs more than computing them on the CPU.
- Evidence: EXP-014 (run output)

## F8: Flash attention was disabled by policy, not capability (verified for correctness)
Stock llama.cpp forces `subgroup_shuffle = false` for AMD on Apple. With shuffle enabled for FA only and head sizes that are multiples of 32, 4,647 / 4,647 flash-attention cases pass on the 5300M. This **supersedes the F2 explanation** ("capability check"): the check is a deliberate workaround for an older MoltenVK. FA is slower than no FA at long context on this GPU (open: tuning).
- Evidence: EXP-009 (`bench/fa-forced.log` verified for the forced run; the guarded 4,647 result is run output)

## F9: The int8 dot-product path is a trap on MoltenVK (verified by tests)
MoltenVK's own lowering gives wrong q8_0 results (60 failures); a correct software dot4 is 4x slower for prompts.
- Evidence: EXP-013

## F10: Gemma 4 hot-tier results are invalid (verified by log line)
The tier rejected all 30 layers (per-expert output scales); the "ours" runs were stock speed. Not yet rerun.
- Evidence: EXP-010

## Open questions (additions)
- Does a Q3/Q2 CPU copy of cold experts raise the flat-routing ceiling, and at what quality cost?
- Do Strata's suffix drafter and MoE-aware controller engage where llama.cpp's n-gram drafters do not?
- How much of the remaining gap to ~20 tokens/s is MoltenVK overhead? (native Windows/Linux driver)
