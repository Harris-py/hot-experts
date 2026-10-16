# bench

| File | What it does |
|---|---|
| `suite/run-all.sh <model> <plan.json> '<-ot regex>' [tag]` | correctness tests (skip with `SKIP_TESTS=1`), speed of plain split vs hot tier (`AUTO_PROF=` / `AUTO_OT=` adds a planner row), perplexity both ways; writes a dated report to `suite/` |
| `suite/*.md` | reports from our LFM2-8B runs (CPU was throttled to ~50%; templates, not evidence) |
| `spec/run-spec.sh <spec-type> [args]` | starts `llama-server` with a speculative mode and measures a code and a chat request (`req-*.json`, `code.py`) |
| `test-mmid-mask.cpp` | CPU `-1` skip correctness test (built by `scripts/setup.sh`) |
| `roundtrip.cpp` | microbenchmark of a GPU upload / compute / download round trip through ggml-vulkan |
| `vkprobe.cpp`, `sgprobe.cpp` | print int8-dot and subgroup capabilities of each Vulkan device |
| `fa-debug.log`, `fa-forced.log` | raw `test-backend-ops -o FLASH_ATTN_EXT` output (the forced-shuffle run behind [FLASH-ATTENTION](../docs/FLASH-ATTENTION.md)) |

Rules that keep numbers honest: alternate A/B runs, print `pmset -g therm` with every result, keep Docker and browsers closed, use real text for anything that depends on routing. The CPU-only baseline is deliberately not part of the suite.
