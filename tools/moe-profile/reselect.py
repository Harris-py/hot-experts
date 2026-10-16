#!/usr/bin/env python3
"""Re-pick the hot experts of a moe-profile JSON for a subset of layers and a new budget.

Layers listed in --gpu-layers keep all their experts on the GPU (plain layer split, via -ot);
the hot tier then only covers the other MoE layers.

usage: reselect.py profile.json --gpu-layers 2-9 --budget-mib 1100 -o out.json
"""
import argparse
import json


def parse_layers(spec):
    out = set()
    for part in filter(None, spec.split(",")):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    ap.add_argument("--gpu-layers", default="")
    ap.add_argument("--budget-mib", type=float, required=True)
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()

    prof = json.load(open(args.profile))
    full = parse_layers(args.gpu_layers)
    budget = args.budget_mib * 1048576

    cands = []
    for L in prof["layers"]:
        if L["expert_bytes"] == 0 or L["il"] in full:
            continue
        for e, n in enumerate(L["train"]):
            cands.append((n / L["expert_bytes"], L["il"], e, L["expert_bytes"]))
    cands.sort(reverse=True)

    hot = {L["il"]: [] for L in prof["layers"]}
    used = 0
    for _, il, e, b in cands:
        if used + b <= budget:
            hot[il].append(e)
            used += b

    def hit(key):
        h = a = 0
        for L in prof["layers"]:
            for e, n in enumerate(L[key]):
                a += n
                if L["il"] in full or e in hot[L["il"]]:
                    h += n
        return h / a if a else 0.0

    full_mib = sum(L["expert_bytes"] * prof["n_expert"] for L in prof["layers"] if L["il"] in full) / 1048576
    for L in prof["layers"]:
        L["hot"] = sorted(hot[L["il"]]) if L["il"] not in full else []
    prof["budget_mib"] = args.budget_mib
    prof["used_mib"] = round(used / 1048576, 1)
    prof["heldout_hit"] = round(hit("heldout"), 4)
    prof["gpu_layers"] = sorted(full)

    # one layer per line, the format llama-moe-hot.cpp reads
    with open(args.out, "w") as f:
        head = {k: v for k, v in prof.items() if k != "layers"}
        f.write(json.dumps(head)[:-1] + ',\n  "layers": [\n')
        f.write(",\n".join("    " + json.dumps(L) for L in prof["layers"]))
        f.write("\n  ]\n}\n")
    print(f"full GPU layers {len(full)} ({full_mib:.0f} MiB) + hot {used / 1048576:.0f} MiB "
          f"-> held-out hit {hit('heldout'):.4f}, CPU-touched MoE layers "
          f"{sum(1 for L in prof['layers'] if L['expert_bytes'] and L['il'] not in full)}")


if __name__ == "__main__":
    main()
