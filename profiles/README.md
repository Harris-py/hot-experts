# Routing profiles and split plans

JSON files produced by `tools/moe-profile/` (format in [ARCHITECTURE](../docs/ARCHITECTURE.md#tools)). Profiles contain counts per layer and expert plus a chosen hot set; they are small and specific to a model file, so regenerate them for a different model or quant.

| File | Model | What it is |
|---|---|---|
| `lfm2-8b-a1b.json` | LFM2-8B-A1B Q4_K_M | profile on `data/llama-docs.txt`, 2.5 GB hot set (86% held-out) |
| `lfm2-code.json`, `lfm2-prose-man.json`, `lfm2-prose-py.json` | same | profiles of other text, for `crosshit.py` cross-domain checks |
| `combo-2-N.json` | same | hand plans: MoE layers 2..N fully on the GPU + hot tier for the rest (`reselect.py`); `combo-2-13b` (12 full layers + 0.75 GB) is the best measured |
| `auto-lfm2.json` | same | plan chosen by `plan-split.py` for 3150 MiB |
| `gemma4-26b-mixed.json` | Gemma 4 26B-A4B | profile on `data/mixed.txt` (12K tokens) |
| `gemma4-plan-{400,600,900}.json` | same | plans for 400 / 600 / 900 MiB hot budgets |
| `lfm2.5-24b-mixed.json` | LFM2.5-24B-A2B QAD-Q4_0 | profile on `data/mixed.txt` (12K tokens) |
| `lfm2.5-plan-{2500,2700,3000}.json`, `lfm2.5-8full-hot.json` | same | plans; `8full-hot` = 8 full layers + 0.2 GB hot |
