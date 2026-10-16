# Merged design: Claude and Codex (2026-10-15)

Sources: `claude-design.md` (this folder) and Codex's plan (Switchboard job j-b2be1b0f). These decisions override both.

1. **Measure llama.cpp's existing `--moe-cache-mib` first** (`src/llama-moe-cache.cpp`: an LRU that uploads missed experts
   from the CPU to the GPU). It needs llama-cli or llama-server, because llama-bench has no flag for it. If it beats
   17.3 tokens/s, build on it.
2. **Static hot tier.** Reuse llama_moe_cache's allocation and accounting, with a static policy ranked by the profile,
   no LRU and no uploads at decode. Copy whole expert bundles (up, gate, down) and keep each tensor's quantization:
   LFM2 mixes Q4_K and Q6_K.
3. **Masking.** On the CPU, `mul_mat_id` skips id -1 and writes zero (`ggml-cpu.c` about line 1653). On the GPU, the first
   version uses a zero-expert slot with no shader change. Vulkan -1 masking (Codex's plan:
   `mul_mat_vec_base.glsl:66`, `count_experts.comp:70`) comes later, as an optimisation.
4. **The graph** (`build_moe_ffn`, `llama-graph.cpp:2121`): keep the 4 route lanes and the original weights. The
   GPU part plus the uploaded CPU part, then the existing reduction. LFM2 has 22 MoE layers (the first 2 are dense).
5. **Overlap.** Explicit fork/join in `ggml_backend_sched` (split_graph, alloc_splits, compute_splits), with separate
   staging and scratch. Don't remove waits (allocator reuse). Vulkan submits first, then the CPU branch runs
   synchronously, then the join. One persistent CPU threadpool with poll 0.
6. **Profile.** cb_eval on `ffn_moe_topk-*`, with a held-out split by document, prefill, decode and verify stats kept
   separate, and a model fingerprint. Never run with the callback during speed runs. Device budget at most 2.5 GB in all.
7. **Speculative decoding.** Built-in ngram-simple, ngram-map and ngram-cache first. Then LFM2-350M only after
   `common_speculative_are_compatible()` and a full tokenizer check. Roll back the LFM2 conv state on rejection.
   Port Strata's suffix drafter only if the built-ins underperform (MIT attribution).
8. **Gates.** KL ≤ 1e-3 and top-1 ≥ 99.5% against the CPU reference. Masked-op tests: all hit, all miss, mixed,
   repeated ids, dirty buffers, Q4_K/Q6_K, batch 1–16. Speed: ≥ 20.8 tokens/s sustained, or keep CPU decode.
   Speculation: ≥ +15%, identical greedy output, and forced rejections at every position.
