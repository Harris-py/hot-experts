# Roadmap

Status as of 2026-10-16. Gains are estimates unless marked measured.

## Done

- [x] Vulkan/MoltenVK build; GPU works for LLMs on an Intel Mac; correctness to 16K context
- [x] Routing profiler, split planner, cross-domain checker
- [x] Hot-expert tier with GPU/CPU split, per-expert scales, zero-slot accounting
- [x] CPU and GPU skip of `-1` lanes; scheduler overlap and batched downloads
- [x] Flash attention enabled safely on Apple+AMD (still slower; off by default)
- [x] Long-chat server for LFM2.5-24B (~11 tokens/s)
- [x] Negative results documented: int8 dot, repacked CPU layout, built-in LRU cache, n-gram drafters

## Next (in order)

1. **Rerun Gemma 4 26B properly** with the scales fix (the tier never loaded in earlier runs).
2. **Port Strata's suffix drafter and MoE-aware controller** into llama.cpp's speculative framework; test with long (~800 token) outputs where code edits repeat the input.
3. **Lower-precision cold experts**: Q4 hot on the GPU, Q3/Q2 for the CPU's share. Directly cuts the CPU bytes per token, the bottleneck for flat-routing models (est. +20–40% on LFM2.5).
4. **Skip low-weight cold experts** (ASET/ACE-style), gated by a KL/quality check.
5. **Flash attention tuning**, q8 KV cache, then the long-context ladder 32K → 64K → 131K.
6. **MTP and DFlash** with the controller choosing between drafters each step (Gemma 4 MTP head is downloaded; Qwen3.6-35B-A3B is the next model).
7. **Expert Deferral** (kTransformers) behind a quality gate.

## Model ladder

| Step | Model | State |
|---|---|---|
| 1 | LFM2-8B-A1B | tuned, +17–25% |
| 2 | LFM2.5-24B-A2B | tie; chat server works |
| 3 | Gemma 4 26B-A4B + MTP | downloaded, benchmark pending |
| 4 | Qwen3.6-35B-A3B (+MTP, DFlash; 262K context) | final target, not downloaded |
| 5 | K2-Horizon-MoVA-36B-A4B | candidate: value-expert attention (MoVA) is a second kind of expert to cache |

## Ideas

Fewer GPU submissions per token (op fusion); next-layer expert prediction; per-domain profiles swapped at run time; a small dynamic LRU tier on top of the static one for flat routing; REAP-pruned models (e.g. Qwen3.6-28B-REAP20); mixed hot/cold quantization of one model.

## Other platforms

- **NVIDIA/CUDA, AMD/ROCm (Linux):** the tier, scheduler and CPU patches are backend-neutral; only the Vulkan shader work is device-specific. Expect a rebuild and a re-measurement against llama.cpp's built-in cache, which works well over fast PCIe. A rented-GPU plan is in [research/CLOUD-BASELINE.md](../research/CLOUD-BASELINE.md).
- **Boot Camp Windows / Linux on this Mac:** a native AMD Vulkan driver would remove the MoltenVK translation layer; likely the biggest single platform gain (untested).
- **Apple Silicon:** memory is unified, so there is no GPU/CPU split to make. What carries over is the profiler plus speculative decoding; the equivalent of the hot tier is "keep hot experts resident in RAM and stream cold ones from SSD" (what Strata's Metal engine does). Not started; needs an M-series Mac to test.
