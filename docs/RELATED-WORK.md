# Related work

What this project builds on and how it differs. Papers are listed with the claim we rely on; results are the authors' own, mostly on NVIDIA GPUs over PCIe.

## Directly followed

- **[Strata](https://github.com/Niko1221/Strata)** (MIT): profile-ranked static expert residency, the GPU computes hits while the CPU computes misses; suffix drafter, MTP and an MoE-aware speculation controller. AMD support starts at RDNA2 with 12 GB (RDNA1 only via HIP on Linux); its Metal engine is Apple Silicon only. We re-implement the ideas on Vulkan/MoltenVK.
- **llama.cpp** (MIT): `--n-cpu-moe`, `-ot`, and the new `--moe-cache-mib` LRU expert cache (merged October 2026).

## Hybrid CPU/GPU MoE inference

- **Fiddler** ([arXiv 2402.07033](https://arxiv.org/abs/2402.07033)): offline popularity profiling, experts cached on the GPU, the CPU computes misses instead of copying weights.
- **HybriMoE** ([arXiv 2504.05897](https://arxiv.org/abs/2504.05897)): dynamic intra-layer CPU/GPU scheduling, impact-driven prefetching, score-based cache; 1.33× prefill / 1.70× decode over kTransformers.
- **kTransformers** ([SOSP '25](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/)): asynchronous CPU/GPU scheduling and **Expert Deferral**, which adds some cold-expert outputs one layer late so both devices stay busy (up to 1.45×, ≤ 0.5% accuracy loss).
- **MoE-Lightning** ([arXiv 2411.11217](https://arxiv.org/abs/2411.11217)): CPU-GPU-I/O pipelining for throughput on small GPUs.
- **DALI** ([arXiv 2602.03495](https://arxiv.org/abs/2602.03495)): workload-aware offloading on local PCs, CPU/GPU load balancing, residual-based prefetching.
- **A 35B MoE on a 6 GB Fermi GPU** ([arXiv 2606.24031](https://arxiv.org/abs/2606.24031)): Qwen3.6-35B-A3B with CPU decode via hand-written int8 SSSE3 kernels and expert pinning; 8.6 tokens/s. Our closest hardware-class comparison.

## Prediction, prefetching and caching policy

- **ExpertFlow** ([arXiv 2410.17954](https://arxiv.org/abs/2410.17954)), **DAOP** ([2501.10375](https://arxiv.org/abs/2501.10375)): routing shifts per sequence, so static sets drift; LRU alone ignores routing patterns.
- **Fate** ([2502.12224](https://arxiv.org/abs/2502.12224)), **ProMoE** ([2410.22134](https://arxiv.org/abs/2410.22134)): predict next-layer experts to prefetch.
- **SP-MoE** ([2510.10302](https://arxiv.org/abs/2510.10302)): use speculative-decoding drafts to predict which experts verification will need.
- **HOBBIT** ([2411.01433](https://arxiv.org/abs/2411.01433)): mixed precision, with cold experts loaded at lower precision.

## Reducing expert work

- **REAP** ([2510.13999](https://arxiv.org/abs/2510.13999), Cerebras): prune rarely useful experts one-shot; near-lossless on code and tool use at 50%.
- **Adaptive expert skipping**: ASET (ACL 2026 Findings), ACE ([2609.05228](https://arxiv.org/abs/2609.05228)), NAEE: skip experts with low router weight.
- Routing statistics for **Qwen3-30B-A3B** ([2608.18261](https://arxiv.org/abs/2608.18261)): 95% of traffic over 52.5% of experts; a static pin at 13.4% budget hits ~59%.

## Speculative decoding for MoE

MTP heads ship with Qwen3.5/3.6 and Gemma 4 (llama.cpp `--spec-type draft-mtp`); DFlash block-diffusion drafters exist for Qwen3.6-35B-A3B. On an MoE, verifying several drafted tokens activates more distinct experts, so the gain is smaller than for dense models (~1.3× vs ~2×). A drafting policy aware of which experts are hot is, as far as we found, unpublished.

## Platform notes

- **MoltenVK**: issues [#1553](https://github.com/KhronosGroup/MoltenVK/issues/1553), [#2750](https://github.com/KhronosGroup/MoltenVK/issues/2750) (AMD subgroup width), PR #2755.
- **llama.cpp on Intel Macs**: issues #15846 (subgroup arithmetic on RDNA), #20029 and #20104 (flash attention producing gibberish on Intel-Mac AMD GPUs).
- Intel Mac + AMD + MoltenVK is thinly documented; the only public data point we found is a Mac Pro 5,1 forum thread. Our measurements of what is slow and why are, to our knowledge, new.
