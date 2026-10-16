# Cloud GPU baseline: plan and cost
Prices checked 2026-10-14. They change, so check again before renting.

## Why rent at all
- **Reference numbers.** What do the same models, engines and flags give on a normal, supported NVIDIA GPU? That's the comparison your 5300M results need.
- **Speed.** Sweeps that take 18 min per point on the Mac take seconds on a 3090/4090.
- **Engines that don't run on the Mac:** vLLM, SGLang, ExLlamaV2, TensorRT-LLM (CUDA only).
- Keep in mind that cloud NVIDIA numbers aren't your research result. They're the yardstick.

## Prices (per GPU-hour)
| GPU (VRAM) | Vast.ai (marketplace) | RunPod |
|---|---|---|
| RTX 3090 (24 GB) | ~$0.14–0.17 | $0.50 |
| RTX 4090 (24 GB) | from ~$0.35 | $0.89 |
| A100 80 GB | (varies) | $1.79 |
| H100 80 GB | (varies) | $2.89–3.99 |
Storage on RunPod: $0.10/GB/month while running, **$0.20/GB/month while stopped**.

## Suggested first campaign (one RTX 3090 or 4090 is enough)
- Models: Llama-3.2-3B Q4_K_M (same file as on the Mac), an 8B, Qwen3-30B-A3B Q4 (MoE, ~17 GB, fits in 24 GB)
- Engines: llama.cpp CUDA, llama.cpp Vulkan (same backend as the Mac), vLLM
- Sweep: context 1K/4K/8K/16K × -fa 0/1 × KV cache f16/q8_0, with perplexity on the same `ctx-text.txt` + `llama-bench`
- ~100–150 runs, mostly under 2 min each

| Item | Hours |
|---|---|
| Setup (build llama.cpp, download models, install vLLM) | 1.5–2 |
| Benchmark runs | 4–6 |
| Mistakes / reruns / idle while you debug | 3–5 |
| **Total** | **~10–12 GPU-hours** |

| Where | Estimated cost |
|---|---|
| Vast.ai RTX 3090 | **~$2–3** |
| Vast.ai RTX 4090 | **~$4–5** |
| RunPod RTX 4090 | ~$9–11 |
| RunPod A100 80 GB (not needed yet) | ~$18–22 |
Plus about $1 for disk (~50 GB for a few days).

**Budget: $10–15 covers the first baseline with room for mistakes.**

## Rules to avoid wasting money
1. Write the run script and test it on the Mac **before** renting. Rent only to execute.
2. **Destroy** the instance when done (not just stop it). Stopped volumes keep billing.
3. Copy logs back right away (`scp`, or push to a private GitHub repo).
4. Same model files, same `ctx-text.txt`, same llama.cpp commit as the Mac, so results are comparable.
5. Log each cloud run as an experiment too (device = "RTX 4090 (Vast, host ID …)").
