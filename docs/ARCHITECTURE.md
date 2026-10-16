# Architecture

hot-experts is a set of five patches to llama.cpp (pinned at `5cdadfc`, 2026-10-14) plus external tools. Nothing here forks the model format: any GGUF MoE model that llama.cpp loads still loads, and with the tier switched off the behaviour is stock.

```
                     ┌───────────────────────── offline ─────────────────────────┐
  tools/moe-profile  │ text ─► model on CPU ─► expert counts per layer ─► JSON    │
  plan-split.py      │ JSON + VRAM budget ─► full-GPU layers + hot expert set     │
                     └────────────────────────────────────────────────────────────┘
                     ┌───────────────────────── at load ──────────────────────────┐
  0001 moe-hot-tier  │ copy hot experts (+1 all-zero expert) of each covered      │
                     │ layer from host memory into one GPU tensor per weight      │
                     └────────────────────────────────────────────────────────────┘
                     ┌───────────────────── every token, every layer ─────────────┐
  0001 graph split   │ router ids ─► gpu ids (hot slot / zero|skip)  ──► GPU chain │
                     │            └► cpu ids (expert id / -1)        ──► CPU chain │
                     │ GPU chain output + CPU chain output = MoE output           │
  0002 scheduler     │ CPU chain first; the GPU chain starts while the CPU runs   │
  0003 / 0004        │ lanes marked -1 are skipped by the CPU and GPU kernels     │
                     └────────────────────────────────────────────────────────────┘
```

## The patches

| Patch | Files | What it does |
|---|---|---|
| `0001-moe-hot-tier` | `src/llama-moe-hot.{h,cpp}`, `llama-graph.{h,cpp}`, `llama-context.{h,cpp}`, `src/CMakeLists.txt` | The hot tier and the hot/cold split of every covered MoE layer |
| `0002-scheduler-overlap` | `ggml/src/ggml-backend.cpp` | Batched GPU→host input downloads; early launch of the GPU split while the CPU computes |
| `0003-cpu-skip-minus-one` | `ggml/src/ggml-cpu/ggml-cpu.c`, `repack.cpp` | CPU `mul_mat_id` treats expert id `-1` as "computed elsewhere": zero row, no weight reads |
| `0004-vulkan-moltenvk-amd` | `ggml/src/ggml-vulkan/*` (17 mat-vec shaders, `soft_dot4.glsl`, host code) | GPU skip of id `-1`; flash attention enabled on Apple+AMD; opt-in int8 dot path; tuning switches |
| `0005-cli-extra-buffer-types` | `common/arg.cpp` | `-ot` accepts the CPU's extra buffer types such as `CPU_REPACK` |

### 0001: the hot tier (`llama-moe-hot`)

- **Profile in.** Reads the JSON from `LLAMA_MOE_HOT_PROFILE`. For every listed layer whose expert tensors are in plain-layout host memory, it allocates one GPU tensor per weight (`gate`, `up`, `down`, or fused `gate_up`) with `n_hot + 1` slots and copies the hot experts in. **The last slot is all zeros**, which dequantizes to zero for every ggml type.
- **Three small maps per layer.** `gpu_map[e]` = slot of expert `e`, or `n_hot` (the zero slot) if cold. `gpu_map_skip[e]` = slot, or `-1` if cold. `cpu_map[e]` = `e` if cold, `-1` if hot.
- **The split** (`build_moe_ffn` in `llama-graph.cpp`). The router's top-k ids are mapped through the maps; the expert FFN is built **twice** by one shared lambda: once on the host weights with `cpu_map` ids (every `MUL_MAT_ID` node pinned to the CPU backend), once on the GPU copies with `gpu_map` ids. The two outputs are added. Hot lanes contribute 0 on the CPU side, cold lanes 0 on the GPU side, so the sum equals the stock result.
- **Small batches skip, large batches use the zero slot.** For `n_tokens <= 8` the GPU chain uses `gpu_map_skip` and the Vulkan mat-vec kernels skip `-1` lanes. Larger (prompt) batches use the zero slot, because the batched kernel has no skip.
- **Per-expert output scales** (Gemma 4) are looked up with the *router's* ids in both halves: a lane computed elsewhere is all zero, and zero times its real expert's scale stays zero.
- **Not supported yet:** expert *biases* (the layer is skipped with a warning), weights already on the GPU or in a repacked CPU layout, Llama-4-style `weight_before_ffn`, more than one GPU. LoRA adapters are untested.

### 0002: scheduler

- **Batched downloads.** Stock `ggml_backend_sched` synchronizes the GPU and does a blocking read for *each* input a CPU split needs. Now every input download is queued and the backend is synchronized once per split. On this MoltenVK path that raised the hot-tier ceiling from 23 to 28 tokens/s.
- **Early launch.** When a CPU split is followed by a GPU split, the GPU split's leading nodes that do not depend on the CPU split's outputs (or on host weights / user inputs) are submitted before the CPU split starts. The cold chain is built first in the graph so the hot chain lands in the following GPU split. Disabled while an eval callback is set (the profiler) and by `GGML_SCHED_NO_EARLY_LAUNCH=1`. Output is bit-identical with it on or off.

### 0003 and 0004: skipping `-1`

Both kernels write zeros for a `-1` expert and read no weights. CPU: `mul_mat_id` row grouping (`ggml-cpu.c`) and the repacked path (`repack.cpp`). Vulkan: a shared helper `mul_mat_id_skip()` in `mul_mat_vec_base.glsl`, called from all 17 mat-vec shaders right after `get_offsets()`.

### 0004: the rest of the Vulkan patch

- **Flash attention on Apple + AMD.** See [FLASH-ATTENTION.md](FLASH-ATTENTION.md).
- **Int8 dot product** (`GGML_VK_FORCE_INTEGER_DOT=1`): MoltenVK advertises `VK_KHR_shader_integer_dot_product` but reports it "not accelerated", so llama.cpp skips the int8 matmul path. The switch forces it on; its own q8_0 mat-vec kernel gives wrong results there, so q8_0 is excluded. `soft_dot4.glsl` replaces `dotPacked4x8EXT` with plain 32-bit ALU ops (an adaptation of Strata's RDNA1 sequence) on Apple builds. Correct on all 3,218 tests, but 4× slower for prompts; **off by default**.

## Tools

| Tool | Purpose |
|---|---|
| `tools/moe-profile/moe-profile.cpp` | Runs text through a model, counts top-k selections per layer via the `ffn_moe_topk-*` graph tensors, splits train/held-out chunks, writes the JSON. CPU-only by default (`--op-offload` to enable GPU offload). |
| `tools/moe-profile/plan-split.py` | Cost-model search over "how many full-GPU layers + which hot experts" for a VRAM budget. |
| `tools/moe-profile/reselect.py` | Re-picks hot experts for a hand-chosen set of full-GPU layers. |
| `tools/moe-profile/crosshit.py` | Hit rate of one plan on another text's routing counts (cross-domain check). |

Profile JSON (one layer per line, which the C++ reader relies on): `{"il": N, "expert_bytes": B, "hot": [...], "train": [counts], "heldout": [counts]}` plus a header with `n_layer`, `n_expert`, `budget_mib`, `used_mib`, `heldout_hit`, and `gpu_layers` for plans.

## Environment switches

| Variable | Effect |
|---|---|
| `LLAMA_MOE_HOT_PROFILE=<json>` | Enable the hot tier with this plan |
| `LLAMA_MOE_HOT_NO_SKIP=1` | Keep the zero-expert slot instead of GPU skip (comparison) |
| `LLAMA_MOE_HOT_DEBUG_NO_CPU=1` | **Timing experiment only, output is wrong**: the CPU computes nothing, showing the ceiling |
| `GGML_SCHED_NO_EARLY_LAUNCH=1` | Disable the overlap |
| `GGML_VK_DISABLE_FA_SHUFFLE=1` | Restore stock behaviour: no flash attention on Apple+AMD |
| `GGML_VK_FORCE_SUBGROUP_SHUFFLE=1` | Re-enable subgroup shuffle for *all* ops (testing only; fails some FA head sizes) |
| `GGML_VK_FORCE_INTEGER_DOT=1` | Force the int8 matmul path (slower here) |
| `GGML_VK_FA_DISABLE_SUBGROUPS=1`, `GGML_VK_FA_NO_OCCUPANCY_LIMIT=1` | Flash-attention tuning experiments (untested results) |

## How correctness is checked

- `bench/test-mmid-mask.cpp`: for F32/Q4_K/Q6_K/Q8_0 and 1–512 tokens, masked rows must be exactly zero and all others match a run with real ids (relative error ≤ 1e-5).
- `test-backend-ops -o MUL_MAT_ID` and `-o MUL_MAT` on Vulkan vs CPU, `-o FLASH_ATTN_EXT` (4,647 cases pass).
- Greedy-decoding comparisons: the same prompt with a feature on and off must give identical text (overlap, GPU skip).
- Perplexity with and without the tier (40 × 512 tokens): 11.427 ± 0.393 vs 11.444 ± 0.394.
- Caveat: GPU and CPU round differently, so GPU-vs-CPU greedy text can diverge after a few dozen tokens; that happens with stock llama.cpp too.
