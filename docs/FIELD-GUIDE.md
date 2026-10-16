# Field guide: running LLMs on an Intel Mac with an AMD GPU

Everything below was learned the hard way on a MacBook Pro with a Radeon Pro 5300M (4 GB) through llama.cpp → Vulkan → MoltenVK → Metal. Each entry says what you see, why, and what to do.

## 1. VRAM overflow is silent

**Symptom:** a model that "should fit" generates at 0.6–1.2 tokens/s (we measured 0.66 on LFM2-8B with everything on the GPU, and 0.82 on LFM2.5 with a tier that was a few hundred MB too big).
**Why:** MoltenVK/Metal pages GPU memory to system RAM instead of failing. Nothing is reported.
**Do:** budget memory explicitly ([Getting started §4](GETTING-STARTED.md#4-budget-the-gpu-memory)): non-expert weights + KV cache + compute buffer + hot tier ≤ ~3.5 GB of the 4079 MiB reported. Each cached layer also needs one extra all-zero expert slot (`plan-split.py` counts it). Shrink the compute buffer with a smaller `-ub` (1.1 GB at `-ub 256` → 266 MB at `-ub 64` on LFM2.5). llama.cpp's own message `failed to fit params to free device memory` just means you set `-ngl`/`-ot` by hand.

## 2. CPU settings that matter when experts live in RAM

- **`--poll 0`**: the default polling made generation erratic (3.2 ± 3.3 vs a steady 11.8 tokens/s).
- **`-t 4`** (not 6 or 12): 4 threads were as fast or faster with experts split across CPU and GPU, and run cooler.
- **`-lm none`** for `llama-bench` (loads into RAM): the old `-mmp 0` flag no longer exists. With mmap the first runs after loading are slow because of page faults, which once produced a misleading "2.3 tokens/s".

## 3. Thermal throttling is your biggest source of noise

The i7-9750H plus the GPU share one cooler. `pmset -g therm` shows `CPU_Speed_Limit`; we saw 40–100% and results swing 2× with it.
**Do:** alternate A/B runs (A B A B), print the speed limit with every result, charge from the right-hand ports, raise the back of the laptop, consider fan-control software, and let it cool between series. A cool machine gives full speed for short runs, but long answers (1,000+ tokens) heat it again: expect ~8 tokens/s where a short test showed 11.

## 4. Memory pressure: close Docker and browsers

Docker Desktop's VM (~4 GB) and Chrome pushed a 32 GB Mac into several GB of swap while a 17 GB model was loaded, halving speeds. Check `memory_pressure` (should say ≥ 70% free) and `sysctl vm.swapusage` before benchmarking.

## 5. `llama-bench` feeds random tokens

Routing on random tokens is not routing on text, so anything that depends on a routing profile (the hot tier) looks worse than it is, especially on models with many experts. Use `llama-completion` or `llama-server` with real prompts for MoE experiments.

## 6. `--op-offload` can wreck chat speed

By default llama.cpp uploads CPU-resident weights to the GPU to process batches of ≥ 32 tokens. For a 100-token chat message that means pushing GBs of experts over PCIe: prompt reading was 10 tokens/s and generation collapsed. Use `--no-op-offload` for chat; keep it for long prompts if you have the VRAM.

## 7. Don't trust the MoltenVK int8 dot-product extension

`VK_KHR_shader_integer_dot_product` is advertised but "not accelerated" (Metal has no dot4). llama.cpp correctly skips the int8 matmul path. Forcing it on gives wrong q8_0 results with MoltenVK's lowering, and a correct software version (`soft_dot4.glsl`) is 4× slower for prompts. The extension is a trap here.

## 8. Flash attention

Off by default on Apple+AMD in stock llama.cpp, and for good reason on this GPU: it works after our fix, but is slower at long context. See [FLASH-ATTENTION.md](FLASH-ATTENTION.md). With the patch applied, `-fa auto` will *select* flash attention where it is supported, so set **`-fa off`** explicitly.

## 9. A repacked CPU layout does not help MoE experts here

`-ot '...=CPU_REPACK'` (enabled by patch 0005) gave 10.2–13.8 vs 14.0–14.3 tokens/s on LFM2.5.

## 10. llama.cpp's built-in expert cache loses on this machine

`--moe-cache-mib` (LRU, uploads missed experts) reached 7–17 tokens/s where a static split gets 25. Over PCIe through MoltenVK, uploading an expert costs more than computing it on the CPU. It was designed for fast-PCIe NVIDIA setups.

## 11. Small things

- macOS has no `timeout`; use `perl -e 'alarm 300; exec @ARGV' cmd ...`.
- `GGML_VK_VISIBLE_DEVICES=0` selects the AMD GPU (the Intel UHD 630 is device 1). Check with `llama-cli --list-devices`.
- Shell redirects: `> file 2>&1`, not `2>&1 > file`.
- `pgrep -f "llama-bench -m"` also matches the shell that is waiting for it; wait on a PID instead.
- Models bigger than ~16 GB plus another model server will not both fit in 32 GB of RAM; stop one first.
- The T2 chip cannot be used for compute. An NVIDIA eGPU does not work on macOS (no drivers).
