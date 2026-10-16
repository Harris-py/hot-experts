#!/usr/bin/env python3
"""Choose the full-GPU layers and the hot experts for a VRAM budget, from a moe-profile JSON.

Cost model per generated token (fitted on LFM2-8B-A1B, 5300M + i7-9750H, MoltenVK):
  t = t0 + A * (MoE layers that touch the CPU) + (expected cold expert bytes) / CPU_BW
Every layer with any cold expert pays A (GPU->CPU handoff + CPU threadpool wake);
cold experts cost their weight bytes at the effective CPU read bandwidth.

Writes the hot-tier profile and prints the -ot argument for llama.cpp.

usage: plan-split.py profile.json --budget-mib 3150 -o plan.json [--a-ms 1.0] [--cpu-gbs 27]
"""
import argparse
import json
import math


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    ap.add_argument("--budget-mib", type=float, required=True, help="VRAM for expert weights (full layers + hot tier)")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--a-ms", type=float, default=1.0, help="cost per CPU-touched MoE layer")
    ap.add_argument("--cpu-gbs", type=float, default=27.0, help="effective CPU weight read bandwidth")
    ap.add_argument("--n-used", type=int, default=0, help="active experts per token (default: from profile, else 4)")
    ap.add_argument("--split", default="train", choices=["train", "heldout"], help="counts used for the choice")
    args = ap.parse_args()

    prof = json.load(open(args.profile))
    n_exp = prof["n_expert"]
    moe = [L for L in prof["layers"] if L["expert_bytes"] > 0]
    budget = args.budget_mib * 1048576

    # selections per token per layer (n_expert_used), from the counts
    def freq(L):
        tot = sum(L[args.split])
        return [c / tot if tot else 0.0 for c in L[args.split]]
    f = {L["il"]: freq(L) for L in moe}
    n_used = args.n_used or prof.get("n_expert_used", 4)

    def cost(full, hot):
        touched = 0
        cold_bytes = 0.0
        for L in moe:
            il = L["il"]
            if il in full:
                continue
            miss = sum(p for e, p in enumerate(f[il]) if e not in hot[il])
            if miss > 1e-6:
                touched += 1
            cold_bytes += n_used * miss * L["expert_bytes"]
        return args.a_ms * touched + cold_bytes / (args.cpu_gbs * 1e9) * 1e3, touched

    def fill_hot(full, rest):
        cands = []
        for L in moe:
            if L["il"] in full:
                continue
            for e, p in enumerate(f[L["il"]]):
                cands.append((p / L["expert_bytes"], L["il"], e, L["expert_bytes"]))
        cands.sort(reverse=True)
        hot = {L["il"]: set() for L in moe}
        # every cached layer also holds an all-zero expert (the slot of cold lanes)
        used_b = sum(L["expert_bytes"] for L in moe if L["il"] not in full)
        for _, il, e, b in cands:
            if used_b + b <= rest:
                hot[il].add(e)
                used_b += b
        return hot, used_b

    # which layers become full: the ones a partial hot tier serves worst (flattest routing)
    def entropy(il):
        return -sum(p * math.log(p) for p in f[il] if p > 0)
    order = sorted((L["il"] for L in moe), key=entropy, reverse=True)

    best = None
    rows = []
    for n_full in range(0, len(moe) + 1):
        full = set(order[:n_full])
        full_b = sum(L["expert_bytes"] * n_exp for L in moe if L["il"] in full)
        if full_b > budget:
            break
        hot, hot_b = fill_hot(full, budget - full_b)
        c, touched = cost(full, hot)
        rows.append((n_full, full_b, hot_b, touched, c))
        if best is None or c < best[0]:
            best = (c, full, hot, full_b, hot_b, touched)

    print(f"{'full':>4} {'full MiB':>8} {'hot MiB':>8} {'CPU layers':>10} {'pred ms':>8}")
    for n_full, fb, hb, t, c in rows:
        mark = " <-" if best and n_full == len(best[1]) else ""
        print(f"{n_full:>4} {fb / 1048576:8.0f} {hb / 1048576:8.0f} {t:>10} {c:8.1f}{mark}")

    c, full, hot, full_b, hot_b, touched = best
    for L in prof["layers"]:
        L["hot"] = sorted(hot.get(L["il"], [])) if L["il"] not in full else []
    prof["gpu_layers"] = sorted(full)
    prof["budget_mib"] = args.budget_mib
    prof["used_mib"] = round((full_b + hot_b) / 1048576, 1)
    with open(args.out, "w") as fo:
        head = {k: v for k, v in prof.items() if k != "layers"}
        fo.write(json.dumps(head)[:-1] + ',\n  "layers": [\n')
        fo.write(",\n".join("    " + json.dumps(L) for L in prof["layers"]))
        fo.write("\n  ]\n}\n")

    cpu_layers = sorted(L["il"] for L in moe if L["il"] not in full)
    ot = "blk\\.(" + "|".join(str(i) for i in cpu_layers) + ")\\.ffn_.*_exps=CPU" if cpu_layers else ""
    print(f"\nchosen: {len(full)} full layers ({full_b / 1048576:.0f} MiB) + hot {hot_b / 1048576:.0f} MiB, "
          f"{touched} CPU-touched layers, predicted {c:.1f} ms of CPU-side cost per token")
    print(f"wrote {args.out}")
    print(f"-ot '{ot}'")


if __name__ == "__main__":
    main()
