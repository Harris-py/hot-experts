# Research notebook
Add a new dated entry at the top of the log below. Never edit old entries. Dead ends count.

---
## 2026-10-16 (Fri)
**Did**
- Found why flash attention was "not supported" on the 5300M: stock llama.cpp forces `subgroup_shuffle = false` for AMD on Apple. Forced it on: 4,759 / 5,321 FA cases pass, the 562 failures are all head sizes 40/72/80 (EXP-009). Enabled shuffle for FA only, and only for head sizes that are multiples of 32: 4,647 / 4,647 pass. FA is correct but slower than no FA at long context; kept `-fa off`.
- Had Codex research the MoltenVK/AMD subgroup history and draft a shuffle-free FA shader as a fallback (not needed).
- Long-chat server for LFM2.5-24B: `--no-op-offload` doubled prompt reading; `-ub 64` freed ~0.8 GB of VRAM for two more full layers. ~11 tokens/s on a 400-token reply.
- Turned the workspace into a repository: patches against pinned llama.cpp, setup and export scripts, docs.

**Surprised by**
- The flash-attention block was a policy, not a limitation: a newer MoltenVK (1.4.2) had already fixed the cause.
- A 1,200-token answer runs at 7-8 tokens/s where a 400-token answer runs at 11: sustained load re-throttles the CPU.
- The LFM2.5 model's code answer had working code with confidently wrong explanations of "bugs" in the previous snippet.

**Mistakes / gaps**
- The FA tuning comparison (occupancy limit, subgroup size) was queued but the session ended before it ran (EXP-009 open item).
- Several results exist only as terminal output; see the status column in results.csv.

**Next**
1. Rerun Gemma 4 26B with the scales fix (EXP-010 is invalid).
2. Port Strata's suffix drafter + controller; test speculation on ~800-token outputs.
3. Lower-precision cold experts; flash-attention tuning; 32K/64K/131K context ladder.

---
## 2026-10-15 (Thu)
**Did**
- Read Strata (MIT): its gfx1012 support is HIP inline assembly (software dot4) and cannot run under MoltenVK. Ported the idea to GLSL anyway (`soft_dot4.glsl`): correct on 3,218 tests, 4x slower (EXP-013).
- Built LFM2-8B-A1B fair baselines (`-lm none --poll 0`), then the whole engine: routing profiler, split planner, hot tier, CPU/GPU skip of expert id -1, scheduler overlap and batched downloads (EXP-007, EXP-008). Best: 12 full layers + 0.75 GB hot = 30.5 tokens/s vs 26.0 stock, perplexity unchanged.
- Measured llama.cpp's built-in `--moe-cache-mib`: 7-17 tokens/s, far below a static split (EXP-014).
- Downloaded Gemma 4 26B-A4B and LFM2.5-24B-A2B; profiled both; LFM2.5 routing is flat and the tier only ties a plain layer split (EXP-011). Speculative n-gram modes did not engage (EXP-012).
- Cross-reviewed the design with Codex; it found a real overflow in my early-launch arrays (fixed).

**Surprised by**
- The first "Strata layout" MoE numbers (2.3 tokens/s) were cold mmap page faults; `-lm none` and `--poll 0` gave 5x.
- All "ours" runs on Gemma executed with the tier **not loaded** (per-expert scales rejected every layer), so the Gemma tie was meaningless. Found by checking the log line.
- Docker and Chrome in the background pushed the Mac into swap and halved every number.

**Mistakes / gaps**
- Trusted benchmark conclusions before confirming the feature was active. Rule from now on: grep the `hot experts of N layers` line in every "ours" run.
- A concurrent queued benchmark contaminated one set of split numbers; those were discarded.

**Next**
1. Check cache activation in every run; rerun Gemma.
2. Suffix drafter + controller port.

---
## 2026-10-14 (Wed)
**Did**
- Built llama.cpp (commit 5cdadfc) with Vulkan in `build-vk`. Downloaded Llama-3.2-3B-Instruct Q4_K_M.
- Ran `test-backend-ops` for flash attention (EXP-001). The 5300M reports every case unsupported. The Intel UHD 630 passes.
- Perplexity at 1K/4K/8K/16K on GPU with -fa 0 (EXP-002–005). No gibberish. 16K took ~18 min.
- Speed baseline ~45 tok/s generation, ~343 tok/s prompt (EXP-006).
- Started CPU comparisons at 8K/16K, then **stopped them** so the 16K GPU run could have the machine alone.
- Looked at Strata: it needs RDNA2+ with ≥12 GB or Apple Silicon, so it won't run here directly. Plan: reimplement its ideas on llama.cpp/Vulkan.

**Surprised by**
- 16K overflowed VRAM (llama.cpp warned) but didn't collapse to 0.6 tok/s.
- FA isn't failing at compile time. The backend refuses it outright on the AMD GPU but allows it on the Intel iGPU.

**Mistakes / gaps**
- Raw logs for 1K/4K/8K and the speed bench weren't saved. Exact commands weren't recorded.
- No CPU reference runs finished.

**Next**
1. Fill in `env.txt` by running `./capture-env.sh` on macOS.
2. Rerun EXP-002–004 and EXP-006 with `| tee logs/...`.
3. CPU reference at 1K–16K.
4. Find why FA is "not supported" on the 5300M.
