# Hot-expert cache and speculative decoding on llama.cpp Vulkan (Claude's design)

Target: Intel MacBook, Radeon Pro 5300M 4 GB (MoltenVK), 6 cores, 32 GB RAM. First model: LFM2-8B-A1B Q4_K_M
(24 layers, 32 experts per layer, 4 used per token). Then Qwen3 30B-A3B (128 experts, 8 used).

## What the measurements say (2026-10-15)

- Generating on CPU only: 17.3 tokens/s. All experts on the CPU and the rest on the GPU: 11.8 (poll 0). The default
  poll 50 is erratic (3.2 ± 3.3), so poll 0 is the default from now on.
- One GPU -> CPU -> GPU round trip is 0.4–0.65 ms, so handoffs are not the main cost. The profile shows the time in the
  CPU expert matmul and in the threadpool waking up.
- So the win has to come from the CPU reading fewer expert bytes (cache hits on the GPU), then from overlap.

## 1. Splitting a MoE layer between the GPU and the CPU

For each MoE layer, keep two copies of the expert weights:
- `exps_hot` on Vulkan: K hot experts plus **one all-zero expert in slot K**, for each of up, gate and down.
- `exps_full` on the CPU: the original tensor, loaded fully into RAM (`-lm none`).

From one routing (`selected_experts`), build two id tensors:
- `ids_gpu = map_gpu[layer][id]`: the hot slot, or K (the zero expert) on a miss.
- `ids_cpu = map_cpu[layer][id]`: the id itself on a miss, or **-1** on a hit.

Both maps are small constant I32 tensors used through `ggml_get_rows`.

Kernel changes:
- **CPU** (`ggml/src/ggml-cpu/ggml-cpu.c`, `ggml_compute_forward_mul_mat_id`, the row-grouping loop at about line 1651):
  `if (i02 < 0) continue;`, and zero the dst rows of skipped (id, token) pairs. This is about 10 lines. act(0) = 0, so
  zeros flow through up, gate and down.
- **Vulkan**: no shader change. A miss computes the zero expert, which costs one expert's GPU bandwidth per miss; that
  is cheap at about 190 GB/s.

Combine: `ffn_out = gpu_part + cpu_part`, both [n_embd, n_used, n_tokens]. Then the existing weights multiply and sum
run unchanged. This goes in `src/llama-graph.cpp` `build_moe_ffn` (about line 2160–2330), behind a new flag
`--expert-cache <profile>`.

Risks:
- Check that `ggml_get_rows` with I32 data runs on Vulkan. If it doesn't, compute the maps on the CPU side (the ids
  are copied there anyway).
- The `assert(i02 >= 0)` in other paths. Search for every read of `ids` in ggml-cpu, including repack/AMX/KleidiAI
  paths.
- Memory: the zero expert costs one expert per layer (~1/32 of a layer).

## 2. Overlap

`ggml_backend_sched` runs splits in order, and CPU compute is synchronous. With the order
`router(GPU) -> hot(GPU) -> miss(CPU)`, the CPU split's input copy waits for the GPU queue, including the hot work.

The fix is a scheduler patch for early input copies, in `ggml/src/ggml-backend.cpp`, `ggml_backend_sched_compute_splits`:
1. When a CPU split's inputs are produced by an earlier GPU split, read them back right after that producer's
   submission, before submitting the next GPU split.
2. Then submit the hot GPU split asynchronously.
3. Run the CPU split while the GPU works.
4. Upload `cpu_part` for the combine.

The graph order must be router, miss (CPU), hot (GPU), combine. Do this as a scheduler option so default behaviour is
unchanged.

The ideal is max(CPU misses, GPU hot) instead of their sum.

## 3. Routing profile and choosing hot experts

- A tool `expert-profile` (llama API plus `cb_eval`) catches `ffn_moe_topk-<il>` tensors and counts
  (layer, expert) frequency over a corpus: lecture text plus past lab reports.
- Output: Strata's `profile.bin` format (`include/strata/core/expert_cache.hpp`: STRP header, ranked pairs). That lets
  us reuse its ranking ideas and its learned-profile update later.
- Choose hot experts by global rank under the VRAM budget, with a minimum per layer. Measure the hit rate on held-out
  text, not the training text (Strata's lesson: in-sample 0.657 vs held-out 0.645).
- Budget: the 5300M has about 3.4 GB usable. Subtract the non-expert weights and a 4K KV cache, and keep the rest for
  experts. LFM2's expert bytes per layer are about 4.4 GB / 24 ≈ 180 MB, so about 15 of 24 layers' worth fits, spread
  across all layers by heat.

## 4. Speculative decoding

- **Start with llama.cpp's built-ins:** a draft model (`--model-draft`) and n-gram/lookup decoding. Draft candidate:
  LFM2-350M, if its tokenizer matches LFM2-8B-A1B (check the vocab size and the tokens).
- **Port Strata's suffix drafter** (`src/spec/suffix_drafter.cpp`, about 100 lines, model-free) for repeated text:
  lab reports quote code, data and handouts.
- **The MoE catch:** verifying k drafted tokens touches up to k×4 distinct experts per layer, so CPU misses grow with k.
  Keep k small (2–4) and let `draft_policy` adapt k from the acceptance rate (Strata's `src/spec/draft_policy.cpp`).
- MTP isn't possible: neither LFM2 nor Qwen3 30B-A3B has an MTP head.

## 5. Milestones (each with a target and a check)

| # | Milestone | Target | Check |
|---|---|---|---|
| M0 | Baselines: whole-layer splits (running), poll 0 default | table in the plan | — |
| M1 | `expert-profile` tool and profile of a lab corpus | held-out hit rate ≥ 0.6 at the budget | counts sum to tokens × layers × 4 |
| M2 | CPU skip of id -1, plus the zero expert | no speed change, identical output | `test-backend-ops -o MUL_MAT_ID` plus a new case with -1 ids |
| M3 | Hot/miss split in `build_moe_ffn` | tg > 17.3 tokens/s (beat CPU only) | top-1 logits identical to CPU only on 200 prompts; perplexity within 0.5% |
| M4 | Early-copy overlap in the scheduler | tg ≥ 1.3× M3 | same as M3 |
| M5 | Speculative decoding: draft model, suffix drafter, adaptive k | ≥ 1.4× on lab-report prompts | output identical at temperature 0 |
| M6 | Qwen3 30B-A3B | ≥ 10 tokens/s | perplexity vs CPU only |

Correctness guard throughout: on startup and every N requests, run a short prompt through both the GPU path and the
CPU-only path. If top-1 tokens or the KL divergence pass a threshold, fall back to CPU only and log it.
