# moe-profile and planners

```bash
# 1. profile: which experts does each MoE layer pick?  (CPU only; --op-offload to use the GPU)
moe-profile -m model.gguf -f data/mixed.txt [-c 512] [--max-tokens 12288] [--heldout 0.2] \
            [--budget-mib 2500] [-t 6] -o profile.json

# 2. plan: full-GPU layers + hot experts for a VRAM budget; prints the matching -ot flag
python3 plan-split.py profile.json --budget-mib 3000 --n-used 4 -o plan.json   # --n-used = experts per token

# 3. check a plan against other text
python3 crosshit.py plan.json other-profile.json [more.json ...]

# hand-pick: layers 2..9 fully on the GPU, 200 MiB of hot experts for the rest
python3 reselect.py profile.json --gpu-layers 2-9 --budget-mib 200 -o plan.json
```

The profiler hooks the `ffn_moe_topk-<layer>` tensors through llama.cpp's eval callback; the last 20% of the chunks are held out so the reported hit rate is on text the hot set was not chosen from. 12K tokens of mixed text is enough to rank experts (about 5–15 minutes depending on the model).
