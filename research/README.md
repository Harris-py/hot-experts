# Inference on unsupported GPUs: research workspace

**Question:** Do LLMs run correctly and fast on an Intel Mac with an AMD RDNA1 GPU
(Radeon Pro 5300M, 4 GB) through llama.cpp's Vulkan backend → MoltenVK → Metal?
Where it breaks, why?

## Files
| File | What it is | Rule |
|---|---|---|
| `NOTEBOOK.md` | Dated daily log: tried, saw, surprised by, next | Add only; never edit old entries |
| `experiments/EXP-NNN.md` | One file per run: exact setup + result | Copy `experiments/_TEMPLATE.md` |
| `logs/` | Raw output of every run | Never edit. Name it `EXP-NNN-<short>.log` |
| `results.csv` | One row per run, for plots/tables | Fill when the run finishes |
| `FINDINGS.md` | Claims, each linked to experiments | This becomes the paper's results section |
| `env.txt` | Hardware/software versions, commit hashes | Re-run `capture-env.sh` when anything changes |
| `CLOUD-BASELINE.md` | Plan + cost for rented-GPU reference runs | |

## Workflow for every run
1. Copy `experiments/_TEMPLATE.md` → `experiments/EXP-NNN.md`, write the **question first**.
2. Run with output saved: `<command> 2>&1 | tee logs/EXP-NNN-<short>.log`
3. Fill in the result + one row in `results.csv`.
4. If it supports or kills a claim, update `FINDINGS.md`.
5. One line in today's `NOTEBOOK.md` entry.
