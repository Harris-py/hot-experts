# hot-experts: full details

The short version is in the [README](../README.md).

**Run 24–35B Mixture-of-Experts language models on a 2019 Intel MacBook.**
Profile-guided hot-expert caching, CPU/GPU overlap and speculative decoding, built as patches on llama.cpp's Vulkan backend (through MoltenVK) and tuned for a 4 GB AMD Radeon Pro 5300M.

> **Status: research prototype, actively developed.** Every number was measured on one laptop that throttles when hot. Read [What works and what doesn't](#what-works-and-what-doesnt) before trusting a headline.

---

## The idea in one minute

A Mixture-of-Experts (MoE) model has dozens of "expert" sub-networks per layer but uses only a handful for each token. A 26B model reads roughly 4B parameters per token, yet *all* 26B must live somewhere. On a laptop with a 4 GB GPU and 32 GB of RAM, most experts sit in RAM and the CPU's memory bandwidth becomes the speed limit.

Routing is lopsided: some experts are picked far more often than others. **hot-experts** exploits that:

```
 once                                    every MoE layer, every token
 ────                                    ────────────────────────────
 text ──► moe-profile                    router picks 4–8 experts
          counts which experts                  │
          each layer really uses                ├─ hot?   ──► GPU  (copy kept in VRAM)
                │                               └─ cold?  ──► CPU  (weights in RAM)
                ▼                                    both run at the same time,
          plan-split.py                              outputs are added
          picks the layers that go fully
          on the GPU + the hot experts
          that fit in what's left of VRAM
```

The design follows [Strata](https://github.com/Niko1221/Strata) (MIT): a profile-ranked static residency table with the CPU computing the misses. Strata's own GPU code needs HIP or Apple Silicon, so this project re-implements the ideas on Vulkan/MoltenVK, where an Intel Mac can run them.

## Results at a glance

Measured generation speed in tokens/s on an Intel MacBook Pro (i7-9750H, 32 GB, Radeon Pro 5300M 4 GB, macOS 15.7.9, MoltenVK 1.4.2). Details, methodology and caveats: [docs/RESULTS.md](RESULTS.md).

| Model (Q4) | Type | Stock llama.cpp, best layout | **hot-experts** | Verdict |
|---|---|---|---|---|
| Llama-3.2-3B | dense | 8 (CPU only) → **45** (GPU) | n/a | the GPU now works at all |
| LFM2-8B-A1B | MoE, 32 experts | 26.0 | **30.5** (3-run bench, perplexity unchanged) up to **32.5** (short runs, with overlap and GPU skip) | **+17% to +25%** |
| LFM2.5-24B-A2B | MoE, 64 experts | 14.0–14.3 | 13.7 | **tie**: routing too flat for 4 GB |
| Gemma 4 26B-A4B | MoE, 128 experts | 8.4–8.9 | not yet measured | earlier runs had the cache switched off by a bug, since fixed |

The same LFM2.5-24B model also runs as a **long-chat server at ~11 tokens/s** with a 32K-token history ([scripts/chat-server.sh](../scripts/chat-server.sh)).

## What works and what doesn't

**Works**
- The GPU is usable on an Intel Mac for LLMs through Vulkan/MoltenVK (5.6× over the CPU on a 3B model), with correct output up to 16K context.
- Hot-expert caching beats the best stock layout by 17–25% when routing is concentrated (LFM2-8B: 2.5 GB of hot experts cover 86% of expert calls).
- Output is identical to stock for the same weights: checked by greedy-decoding comparisons, perplexity (11.44 vs 11.43), and 4,647/4,647 flash-attention and 939/939 expert-matmul tests.
- Flash attention now runs on the 5300M (it was being switched off by a blanket Apple+AMD workaround that a newer MoltenVK made obsolete): [docs/FLASH-ATTENTION.md](FLASH-ATTENTION.md).

**Doesn't (yet)**
- When routing is flat (LFM2.5-24B: 3 GB of hot experts cover only 44%), the cache can't beat a plain layer split. The limit becomes CPU memory speed.
- Flash attention works but is *slower* than no flash attention at long context on this GPU. Keep `-fa off` for now.
- Int8 dot-product kernels (our port of Strata's RDNA1 trick) are correct but 4× slower here: Metal has no hardware dot4.
- llama.cpp's built-in `--moe-cache-mib` (an LRU cache that uploads misses) is far slower than a static tier on this machine (7–17 tokens/s): PCIe uploads lose to computing on the CPU.
- Speculative decoding: llama.cpp's n-gram drafters barely engage on a reasoning model. Strata's suffix drafter and MoE-aware controller are not ported yet.

Every dead end is written up in [docs/FIELD-GUIDE.md](FIELD-GUIDE.md) so nobody repeats it.

## Quick start

```bash
brew install cmake molten-vk vulkan-headers vulkan-loader shaderc
git clone <this repo> hot-experts && cd hot-experts

scripts/setup.sh                                    # pinned llama.cpp + our 5 patches + Vulkan build (15–30 min)
scripts/fetch-models.sh scripts/models/lfm2-8b.txt  # 5 GB, resumes if the network drops
scripts/make-corpus.sh                              # profiling text from files on your machine

# 1. which experts does the model really use?  (CPU only, ~5 min)
tools/moe-profile/moe-profile -m models/LFM2-8B-A1B-Q4_K_M.gguf -f data/mixed.txt \
    --max-tokens 12288 -o profiles/my-lfm2.json

# 2. choose the GPU/CPU split for your VRAM budget; it prints the matching -ot flag
python3 tools/moe-profile/plan-split.py profiles/my-lfm2.json --budget-mib 3000 -o profiles/my-lfm2-plan.json
```

Then run with the plan (full walkthrough, memory budgeting and troubleshooting: [docs/GETTING-STARTED.md](GETTING-STARTED.md)):

```bash
export GGML_VK_VISIBLE_DEVICES=0 VK_ICD_FILENAMES=$(brew --prefix molten-vk)/etc/vulkan/icd.d/MoltenVK_icd.json
LLAMA_MOE_HOT_PROFILE=profiles/my-lfm2-plan.json llama.cpp/build-vk/bin/llama-server \
    -m models/LFM2-8B-A1B-Q4_K_M.gguf -fa off -ngl 99 --poll 0 -t 4 \
    -ot '<the -ot line plan-split.py printed>'
```

## Repository map

| Path | What it is |
|---|---|
| [`patches/`](../patches/) | Our changes to llama.cpp as five patches against a pinned commit ([patches/README.md](../patches/README.md)) |
| [`tools/moe-profile/`](../tools/moe-profile/) | Routing profiler, split planner, cross-domain checker |
| [`scripts/`](../scripts/) | `setup.sh`, `fetch-models.sh`, `make-corpus.sh`, `chat-server.sh`, `export-patch.sh` |
| [`bench/`](../bench/) | Regression + benchmark suite, speculative-decoding runner, correctness tests, Vulkan probes |
| [`profiles/`](../profiles/) | Routing profiles and split plans for the models we tested |
| [`docs/`](./) | Architecture, results, field guide, related work, roadmap, original designs |
| [`research/`](../research/) | The lab notebook: dated log, one file per experiment, claims linked to evidence |
| `data/` | Profiling and perplexity text (one file committed; the rest is rebuilt locally) |

## Documentation

| | |
|---|---|
| [Getting started](GETTING-STARTED.md) | full walkthrough, memory budgeting, running a chat server |
| [Architecture](ARCHITECTURE.md) | how each patch works, every environment switch, what is not supported |
| [Results](RESULTS.md) | all measurements, methodology, caveats |
| [Field guide](FIELD-GUIDE.md) | the traps on an Intel Mac + MoltenVK and how to avoid them |
| [Flash attention](FLASH-ATTENTION.md) | why it was off, the fix, and the remaining performance gap |
| [Related work](RELATED-WORK.md) | papers and projects this builds on |
| [Roadmap](ROADMAP.md) | what's next, ranked |
| [Lab notebook](../research/NOTEBOOK.md) | day-by-day record, including dead ends |

## Credits and licenses

Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) and inspired by [Strata](https://github.com/Niko1221/Strata) (MIT); the int8 dot-product shader adapts Strata's RDNA1 sequence, which itself comes from llama.cpp's CUDA code. The design was cross-reviewed with OpenAI Codex. See [NOTICE](../NOTICE). Original code in this repository is MIT licensed ([LICENSE](../LICENSE)); the patches apply to MIT-licensed llama.cpp. Model weights are not included and keep their own licenses.
