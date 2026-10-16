# Results

All measurements: Intel MacBook Pro, Core i7-9750H (6 cores / 12 threads, AVX2), 32 GB DDR4, AMD Radeon Pro 5300M 4 GB (Navi 14, RDNA1) + Intel UHD 630, macOS 15.7.9, MoltenVK 1.4.2, llama.cpp `5cdadfc` + these patches. Environment capture: [research/env.txt](../research/env.txt).

**How much to trust a number.** *Saved* = a log or report is in the repo. *Run output* = read off the terminal during the session, not saved. Raw benchmark output was often not kept; [research/FINDINGS.md](../research/FINDINGS.md) tracks which claims have evidence. Speeds are generation tokens/s unless stated.

**Two things distort every number on this machine:**
1. **Thermal throttling.** `CPU_Speed_Limit` (from `pmset -g therm`) ranged 40–100% during our runs. Always compare A/B runs that were *alternated*, and note the limit. Single runs are marked.
2. **Memory pressure.** Docker and Chrome in the background pushed the Mac into swap and halved speeds until they were closed.

## 1. Making the GPU work (dense Llama-3.2-3B Q4_K_M)

| | Prompt (512) | Generation | Source |
|---|---|---|---|
| CPU only | 30 | 8 | run output |
| GPU, `-fa 0` | 343 | 45 | [EXP-006](../research/experiments/EXP-006.md), run output |
| GPU chat, `-c 4096` | 135 | 23.5 | run output |

Perplexity on `data/llama-docs.txt` with `-fa 0` stays sane to 16K context (1K 11.67, 2K 8.65, 4K 9.98, 8K 5.85, 16K 3.93; the 16K run is [saved](../research/logs/ppl-16k-gpu.log), 1,061 s, ~31 prompt tokens/s). CPU and GPU agree where both were run (1K 11.62 vs 11.67, 2K 8.64 vs 8.65, 4K 9.89 vs 9.98). Perplexity falls with context here because the text is repetitive documentation, so only compare within this table.

## 2. LFM2-8B-A1B (MoE: 24 layers of which 22 MoE, 32 experts, 4 active)

### Routing concentration

Share of expert calls served by the best hot set that fits a VRAM budget (profiled on `data/llama-docs.txt`, measured on held-out chunks):

| Hot budget | 0.5 GB | 1 GB | 1.5 GB | 2 GB | 2.5 GB | 3 GB |
|---|---|---|---|---|---|---|
| Hit rate | 38% | 56% | 68% | 78% | 86% | 92% |

Different text, same plan (`tools/moe-profile/crosshit.py`): 12 full layers + hot tier serves 91% on the docs it was built from, 89% on C++ code, 83% on man pages, 88% on Python docs. Hot-tier-only: 86 / 80 / 76 / 81. Profiling on mixed text (`data/mixed.txt`) closes most of the gap.

### Speed (quiet machine, `llama-bench -fa 0 -lm none -p 0 -n 128 -r 3 --poll 0 -t 4`, run output)

| Setup | tokens/s |
|---|---|
| All experts on CPU | 14.5 |
| Plain layer split (MoE layers 2–15 on GPU) | **26.0** |
| Hot tier only, 2.5 GB (every layer touches the CPU) | 21.2 |
| ...same with the CPU doing no work (ceiling, wrong output) | 28.2 |
| 10 full layers + 1.15 GB hot | 28.3 |
| **12 full layers + 0.75 GB hot** | **30.5** |
| 14 full layers + 0.3 GB hot | 30.0 |

Perplexity (40 × 512 tokens of `data/ppl-text.txt`): plain split **11.427 ± 0.393**, with tier **11.444 ± 0.394**. No measurable change.

Later features, single `llama-completion` runs on a 96-token greedy prompt (run output; each feature was checked for **identical text**):

| Feature | Before → after |
|---|---|
| Overlap (early launch of the GPU split) | 25.2 → 27.7 |
| Vulkan skip of `-1` lanes | 31.5 → 32.5 |
| Batched GPU→host downloads | tier ceiling 23 → 28 |

### Things that did not help (same model)

| Experiment | Result |
|---|---|
| llama.cpp built-in `--moe-cache-mib` (LRU, uploads misses), all experts host | 7.1 / 11.5 / 17.2 at 1 / 2 / 2.8 GB, vs 25.0 for a plain split in the same test |
| `--poll` default (50) | 3.2 ± 3.3 vs 11.8 at `--poll 0`: the default is erratic with CPU-resident experts |
| 4 vs 6 threads | 4 threads as fast or faster once experts are split |
| Int8 dot path (MoltenVK's own) | wrong results for q8_0 (60 test failures); 102 prompt / 23.4 gen vs 421 / 27.6 |
| Int8 dot path (our `soft_dot4`) | correct (939 + 2,279 tests) but 95 prompt / 12.2 gen |

A full automated report from a throttled machine is in [bench/suite/](../bench/suite/); treat it as a template, not as evidence (speed limit was ~50%).

## 3. LFM2.5-24B-A2B QAD-Q4_0 (MoE: 40 layers, 64 experts, 4 active, 2.45B active)

Routing is flat: 3 GB of hot experts serve only **44%** of calls on held-out text (1 GB 22%, 2 GB 35%). Non-expert weights are small (0.63 GB), so ~3 GB are available for experts. Real-text generation, `llama-completion`, alternating runs (run output):

| Setup | tokens/s |
|---|---|
| Stock, all experts on CPU | 12.6, 12.8 |
| **Stock, best layer split (9 full layers)** | **13.9–14.3** (8 cool-machine runs; 12.4–13.0 when throttled) |
| Ours: 8 full + small hot tier (21 layers cached) | 13.7, 13.7 |
| Ours: 5 full + 0.9–1.1 GB hot tier | 13.5, 13.0, 11.7, 11.7 (CPU speed limit fell 73% → 53% during this set) |
| Stock split with the CPU experts repacked (`CPU_REPACK`) | 10.2, 13.8 |

**Verdict: a tie.** Each extra layer that touches the CPU costs a handoff, and a ~4-point gain in coverage cancels out. The limit is the CPU reading ~0.6 GB of cold experts per token.

An early plan overflowed VRAM (0.82 tokens/s) because the planner did not count the all-zero expert slot each cached layer needs; `plan-split.py` now does.

### Long-chat server (`scripts/chat-server.sh`)

6 full layers, `-ub 64`, `--no-op-offload`, `-c 32768`: prompt reading **24 tokens/s**, generation **11.3 tokens/s** on a 400-token reply with the CPU at full speed; **7.4–8.2** on ~1,200-token replies when sustained load throttles the CPU. Conversation history is cached between messages, so a reply reads only the new message. (Run output.)

### Speculative decoding (llama.cpp built-in n-gram drafters, `llama-server`, 256-token replies)

| Mode | Prompt | tokens/s | Drafted → accepted |
|---|---|---|---|
| none | code / chat | 11.5, 12.0 / 10.9, 11.9 | n/a |
| ngram-simple | code | 11.2 | 13 → 4 |
| ngram-simple | chat | 12.3 | 0 |
| ngram-mod | code / chat | 12.3 / 12.1 | 0 |

The drafters almost never engage: the first 256 tokens of a reasoning model are its thinking, with nothing to copy. Differences are throttling noise. Longer outputs and Strata's drafter are future work ([ROADMAP](ROADMAP.md)).

## 4. Gemma 4 26B-A4B UD-Q4_K_M (MoE: 30 layers, 128 experts, 8 active, 4B active)

Routing in between: 2.5 GB of hot experts would serve 68% of held-out calls (0.5 GB 27%, 1 GB 42%, 2 GB 60%, 3 GB 73%). But the non-expert weights take **2.46 GB**, leaving only **~0.9 GB** of VRAM for experts.

| Setup | tokens/s |
|---|---|
| Stock, all experts on CPU (`llama-bench`, random tokens) | 6.8–8.4 |
| Stock, all experts on CPU (`llama-completion`, real text) | 8.8, 8.8, 8.4, 8.9 |

> **Invalid runs.** Every "hot tier" run on Gemma (7.6–8.8 tokens/s) executed with the tier **not loaded**: it rejected all 30 layers because Gemma uses per-expert output scales. Those numbers are stock speed plus noise and say nothing about the idea. Scales are now supported (patch 0001) but the benchmark has **not been rerun**.

## 5. Flash attention

See [FLASH-ATTENTION.md](FLASH-ATTENTION.md) for the full story. Summary: 0 of 5,332 flash-attention cases were supported; after the fix 4,647 of 4,647 pass (unusual head sizes fall back). On Llama-3.2-3B: generation 44.6 → 47.5 at short context, but prompt reading 341 → 249 (512 tokens) and, at 8K depth, 80 → 23 prompt / 18.1 → 14.5 generation (that last comparison was confounded by a 46% vs 100% CPU speed limit). Keep `-fa off`.

## Reproducing

`bench/suite/run-all.sh` (speed + perplexity + correctness for one model), `bench/spec/run-spec.sh` (speculative modes), `bench/test-mmid-mask` (CPU skip test), `research/capture-env.sh` (record your environment). Methodology rules: alternate A/B runs, record `pmset -g therm`, keep Docker/Chrome closed, use real text for anything involving a routing profile (`llama-bench` feeds random tokens).
