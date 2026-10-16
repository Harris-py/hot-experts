#!/usr/bin/env python3
"""Hit rate of one profile's hot set (and full-GPU layers) on another text's routing counts.

usage: crosshit.py plan.json other-profile.json [more-profiles.json ...]
plan.json: a profile whose "hot" lists (and optional "gpu_layers") define what is on the GPU.
other-profile.json: moe-profile output for a different text; train + heldout counts are both used.
"""
import json
import sys


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    plan = json.load(open(sys.argv[1]))
    full = set(plan.get("gpu_layers", []))
    hot = {L["il"]: set(L["hot"]) for L in plan["layers"]}
    print(f"plan {sys.argv[1]}: {len(full)} full layers, {sum(len(h) for h in hot.values())} hot experts")
    for path in sys.argv[2:]:
        other = json.load(open(path))
        h = a = 0
        worst = []
        for L in other["layers"]:
            if L["expert_bytes"] == 0:
                continue
            counts = [x + y for x, y in zip(L["train"], L["heldout"])]
            tot = sum(counts)
            lh = tot if L["il"] in full else sum(c for e, c in enumerate(counts) if e in hot.get(L["il"], ()))
            h += lh
            a += tot
            if L["il"] not in full and tot:
                worst.append((lh / tot, L["il"]))
        worst.sort()
        print(f"  {path}: hit {h / a:.4f}; weakest cached layers " +
              ", ".join(f"{il}:{r:.2f}" for r, il in worst[:3]))


if __name__ == "__main__":
    main()
