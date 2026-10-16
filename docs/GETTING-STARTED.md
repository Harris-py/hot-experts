# Getting started

A complete walkthrough from a clean Mac to a tuned MoE model. About 1 hour plus build and download time.

**You need:** an Mac with an AMD GPU (tested: Radeon Pro 5300M, 4 GB), 32 GB RAM recommended, macOS with Homebrew, ~60 GB of free disk for the models you want.

## 1. Install and build

```bash
brew install cmake molten-vk vulkan-headers vulkan-loader shaderc
scripts/setup.sh
```

`setup.sh` fetches llama.cpp at the pinned commit `5cdadfc` into `llama.cpp/`, applies the five patches from `patches/`, builds with `-DGGML_VULKAN=ON -DGGML_METAL=OFF`, and compiles the helper tools. It is safe to re-run (patches already applied are skipped). `SKIP_BUILD=1 scripts/setup.sh` stops after patching.

Every run needs the MoltenVK driver on the path:

```bash
export GGML_VK_VISIBLE_DEVICES=0      # 0 = the AMD GPU on the tested Mac; check with `llama-cli --list-devices`
export VK_ICD_FILENAMES=$(brew --prefix molten-vk)/etc/vulkan/icd.d/MoltenVK_icd.json
```

## 2. Get a model

```bash
scripts/fetch-models.sh scripts/models/lfm2-8b.txt     # LFM2-8B-A1B Q4_K_M, 5 GB
scripts/fetch-models.sh scripts/models/lfm2.5-24b.txt  # LFM2.5-24B-A2B QAD-Q4_0, 13.6 GB
scripts/fetch-models.sh scripts/models/gemma4-26b.txt  # Gemma 4 26B-A4B Q4_K_M + MTP head, 17.4 GB
```

The downloader resumes, retries stalled transfers and checks the exact byte size against Hugging Face. To add a model, add a line to a list file: `<hf repo> <file> <folder under models/>`.

## 3. Profile the model

```bash
scripts/make-corpus.sh        # builds data/mixed.txt: docs + code + man pages + Python docs
tools/moe-profile/moe-profile -m models/LFM2-8B-A1B-Q4_K_M.gguf -f data/mixed.txt \
    --max-tokens 12288 -c 512 -t 6 --budget-mib 2500 -o profiles/lfm2-8b.json
```

The profiler runs the text through the model on the CPU and counts which experts each layer picks (it hooks the `ffn_moe_topk-*` tensors). The last 20% of the chunks are held out, and the printed table reports the share of expert calls a hot set would have served on text it never saw:

```
budget MiB   used MiB    train hit held-out hit
      2500       2496       0.8525       0.8582
```

12K tokens is enough to rank experts; the routing counts do not depend on speed. Profile on text that resembles how you will use the model: coverage drops 2–10 points on other kinds of text (see [RESULTS.md](RESULTS.md)).

## 4. Budget the GPU memory

The 5300M reports about 4079 MiB free. Subtract, in MiB:

| Item | How to find it |
|---|---|
| non-expert weights | run once with `-ot exps=CPU -v` and read `Vulkan0 model buffer size` |
| KV cache | `Vulkan0 KV buffer size` (scales with `-c`) |
| compute buffer | `Vulkan0 compute buffer size` (shrinks with a smaller `-ub`) |
| headroom | keep ~500 MiB free |

What remains is the **budget for experts** (full layers + hot tier). Overfilling it does not fail loudly: MoltenVK silently pages and generation drops below 1 token/s ([field guide](FIELD-GUIDE.md#1-vram-overflow-is-silent)).

Example budgets we used: LFM2-8B 3150 MiB; LFM2.5-24B ~2700 MiB; Gemma 4 26B only ~900 MiB (its non-expert weights take 2.46 GB).

## 5. Plan the split

```bash
python3 tools/moe-profile/plan-split.py profiles/lfm2-8b.json --budget-mib 3150 -o profiles/lfm2-8b-plan.json
```

It tries every number of "full GPU" layers, fills the rest of the budget with the highest-value hot experts (each cached layer also costs one all-zero expert slot), predicts the CPU-side cost per token, and picks the cheapest. It prints the table and the `-ot` flag that keeps the other layers' experts in RAM:

```
chosen: 15 full layers (2979 MiB) + hot 170 MiB, 7 CPU-touched layers ...
-ot 'blk\.(10|11|14|16|21|22|23)\.ffn_.*_exps=CPU'
```

Two cost-model constants can be tuned: `--a-ms` (handoff cost per CPU-touched layer, default 1.0) and `--cpu-gbs` (effective CPU read speed, default 27). To test a hand-picked split use `tools/moe-profile/reselect.py`.

## 6. Run it

```bash
LLAMA_MOE_HOT_PROFILE=profiles/lfm2-8b-plan.json llama.cpp/build-vk/bin/llama-completion \
  -m models/LFM2-8B-A1B-Q4_K_M.gguf -fa off -ngl 99 --poll 0 -t 4 -ub 256 -c 2048 \
  -ot '<the printed -ot line>' -no-cnv -n 200 -p "Explain how a hash map handles collisions."
```

The log should say `hot experts of N layers on Vulkan0, X MiB`. If it does not, the tier did not load (see [troubleshooting](#troubleshooting)).

Settings that mattered most: `-fa off`, `--poll 0`, `-t 4`, `-ngl 99` with `-ot` doing the splitting.

## 7. A long-chat server

```bash
scripts/chat-server.sh          # LFM2.5-24B on http://127.0.0.1:8080 (web UI + OpenAI-compatible API)
```

It keeps a 32K-token history in memory between messages, so each reply only reads the new message. See the script header for the memory budget. Any OpenAI-compatible client can use `http://127.0.0.1:8080/v1` with model `lfm2.5-24b`. Keep it on `127.0.0.1`: exposing a model server that tools can drive to the internet is a security risk.

## 8. Check your own numbers

```bash
bench/suite/run-all.sh <model.gguf> <plan.json> '<-ot regex for the plain split>' my-model
bench/test-mmid-mask            # CPU skip-expert test (built by setup.sh)
```

The suite runs correctness tests, then speed for the plain split vs the hot tier, then perplexity. Alternate A/B runs rather than running one setup after the other: the CPU throttles as it heats, which otherwise biases whichever ran second. `pmset -g therm` shows the current `CPU_Speed_Limit`.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Speed under 1–2 tokens/s | VRAM overflow. Lower the budget, use fewer full layers, or a smaller `-ub`/`-c`. |
| No `hot experts of ...` line | Profile path wrong, or the layers were rejected: layers with expert *biases* aren't supported (a warning names them); experts already on the GPU or in a repacked CPU layout are skipped. Run with `-v` and grep `impl:`. |
| `common_fit_params: failed to fit params` | Informational: llama.cpp's auto-fitter gives up because you set `-ngl`/`-ot` by hand. |
| Numbers differ wildly between runs | Thermal throttling or memory pressure. Check `pmset -g therm` and `memory_pressure`; quit Docker/Chrome. |
| Wrong output after enabling flash attention | Use `-fa off`; for odd head sizes FA is refused automatically. `GGML_VK_DISABLE_FA_SHUFFLE=1` restores stock behaviour. |
