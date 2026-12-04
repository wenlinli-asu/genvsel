"""Paired analysis for the main run.

python analyze_main.py results/main
Unit of pairing: (instance, seed). Reference value per instance = best primal over all runs.
Reports per-arm shifted geometric mean of the primal integral, final primal gap to reference,
paired ratios with Wilcoxon signed-rank p-values, win counts, and the pre-registered decision.
"""
import glob
import json
import math
import os
import sys
from collections import defaultdict

from scipy.stats import wilcoxon

from analyze import primal_integral, primal_gap, sgm


def load(d):
    runs = [json.load(open(f)) for f in glob.glob(os.path.join(d, "*.json"))]
    bad = [r for r in runs if r.get("slept_s", 0) > 5 or r["wall"] > r["time_limit"] + 30]
    if bad:
        print(f"excluded {len(bad)} runs disturbed by machine sleep / overrun")
    runs = [r for r in runs if r not in bad]
    ref = defaultdict(lambda: math.inf)
    for r in runs:
        ref[r["stem"]] = min(ref[r["stem"]], r["primal"])
    table = {}
    for r in runs:
        key = (os.path.basename(r["stem"]), r["seed"])
        table.setdefault(key, {})[r["arm"]] = dict(
            pi=primal_integral(r["improvements"], ref[r["stem"]], r["time_limit"]),
            fgap=primal_gap(r["primal"], ref[r["stem"]]),
            inj=sum(1 for _, _, s in r["improvements"] if s != "scip"),
            acts=sum(1 for h in r["history"] if "kind" in h),
            llm=r.get("llm"))
    return table


def main(d):
    table = load(d)
    arms = sorted({a for v in table.values() for a in v})
    full = {k: v for k, v in table.items() if all(a in v for a in arms)}
    print(f"complete paired blocks (instance, seed): {len(full)} of {len(table)}; arms {arms}\n")
    print(f"{'arm':5} {'PI (SGM)':>10} {'final gap to best (mean)':>25} {'injected impr.':>15} "
          f"{'actions':>8} {'LLM calls':>10} {'tokens in/out':>16}")
    for a in arms:
        xs = [v[a] for v in full.values()]
        calls = sum((x["llm"] or {}).get("calls", 0) for x in xs)
        tin = sum((x["llm"] or {}).get("input_tokens", 0) for x in xs)
        tout = sum((x["llm"] or {}).get("output_tokens", 0) for x in xs)
        print(f"{a:5} {sgm([x['pi'] for x in xs]):10.5f} {sum(x['fgap'] for x in xs) / len(xs):25.4%} "
              f"{sum(x['inj'] for x in xs):15d} {sum(x['acts'] for x in xs):8d} {calls:10d} "
              f"{tin:>8}/{tout:<8}")

    def compare(a, b):
        pa = [v[a]["pi"] for v in full.values()]
        pb = [v[b]["pi"] for v in full.values()]
        ratio = math.exp(sum(math.log((x + 1e-4) / (y + 1e-4)) for x, y in zip(pa, pb)) / len(pa))
        wins = sum(x < y - 1e-9 for x, y in zip(pa, pb))
        losses = sum(x > y + 1e-9 for x, y in zip(pa, pb))
        try:
            p = wilcoxon(pa, pb).pvalue
        except ValueError:
            p = float("nan")
        print(f"{a} vs {b}: geo-mean PI ratio {ratio:.3f} ({(1 - ratio):+.1%} better if >0), "
              f"wins/losses {wins}/{losses}, Wilcoxon p={p:.3g}")
        return ratio, p

    print()
    res = {}
    for a, b in (("A4", "A2"), ("A4", "A7"), ("A4", "A0"), ("A2", "A0"), ("A7", "A0"), ("A2", "A7"),
                 ("A4", "A5"), ("A5", "A2"), ("A5", "A7"),
                 ("A8", "A2"), ("A4", "A8"), ("A8", "A7"),
                 ("A5", "A6"), ("A4", "A6"), ("A6", "A2"), ("A6", "A7"),
                 ("A5", "A6b"), ("A6", "A6b"), ("A6b", "A2"), ("A6b", "A7"), ("A6b", "A0")):
        if a in arms and b in arms:
            res[(a, b)] = compare(a, b)

    # per-instance view (mean over seeds)
    print(f"\n{'instance':12}" + "".join(f"{a:>10}" for a in arms))
    for inst in sorted({k[0] for k in full}):
        row = f"{inst:12}"
        for a in arms:
            v = [full[k][a]["pi"] for k in full if k[0] == inst]
            row += f"{sum(v) / len(v):10.5f}"
        print(row)

    if ("A4", "A2") in res:
        r42, p42 = res[("A4", "A2")]
        best_sel = min(("A2", "A7"), key=lambda s: sgm([v[s]["pi"] for v in full.values()]))
        rb, pb = res.get(("A4", best_sel), (r42, p42))
        print(f"\nPre-registered check: A4 vs best select arm ({best_sel}): "
              f"{(1 - rb):+.1%}, p={pb:.3g} ->",
              "GO (>=10% and p<0.05)" if rb <= 0.9 and pb < 0.05 else
              "UNCLEAR (5-10% or not significant)" if rb <= 0.95 else "NO-GO (<5%)")


if __name__ == "__main__":
    main(sys.argv[1])
