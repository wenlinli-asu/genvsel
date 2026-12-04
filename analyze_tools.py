"""Does the time budget or the sub-MIP tool steer the LLM toward LNS?

python analyze_tools.py results/main results/exp_tools
A5L = A5 with 180 s per heuristic; A5N = A5 without any MILP solver access.
Pairs are (instance, seed) blocks present for every compared arm (the pilot is seed 0 only).
Reference per instance = best primal over all runs in both directories.
"""
import glob
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

from scipy.stats import wilcoxon

from analyze import primal_integral, sgm

dirs = sys.argv[1:]
runs = [json.load(open(f)) for d in dirs for f in glob.glob(os.path.join(d, "*.json"))]
runs = [r for r in runs if r.get("slept_s", 0) <= 5 and r["wall"] <= r["time_limit"] + 30]
ref = defaultdict(lambda: math.inf)
for r in runs:
    ref[os.path.basename(r["stem"])] = min(ref[os.path.basename(r["stem"])], r["primal"])
R = {(os.path.basename(r["stem"]), r["seed"], r["arm"]): r for r in runs}
ARMS = ["A0", "A2", "A4", "A5", "A5L", "A5N", "A6b"]
new_keys = sorted({(k[0], k[1]) for k in R if k[2] in ("A5L", "A5N")})
keys = [k for k in new_keys if all(k + (a,) in R for a in ARMS)]
pi = {(k, a): primal_integral(R[k + (a,)]["improvements"], ref[k[0]], R[k + (a,)]["time_limit"])
      for k in keys for a in ARMS}
print(f"paired blocks: {len(keys)}  {keys[:3]}...\n")
print(f"{'arm':4} {'PI SGM':>8} {'final gap mean':>15} {'code decisions':>15} {'improved %':>11}")
for a in ARMS:
    hs = [h for k in keys for h in R[k + (a,)]["history"] if h.get("kind") == "code"]
    gaps = [abs(R[k + (a,)]["primal"] - ref[k[0]]) / abs(ref[k[0]]) for k in keys]
    imp = 100 * sum(bool(h.get("improved_incumbent")) for h in hs) / len(hs) if hs else float("nan")
    print(f"{a:4} {sgm([pi[(k, a)] for k in keys]):8.5f} {sum(gaps) / len(gaps):15.4%} "
          f"{len(hs):15d} {imp:11.1f}")

print()
for a, b in (("A5L", "A5"), ("A5N", "A5"), ("A5N", "A5L"), ("A5N", "A2"), ("A5N", "A0"),
             ("A5N", "A6b"), ("A5L", "A6b")):
    pa = [pi[(k, a)] for k in keys]
    pb = [pi[(k, b)] for k in keys]
    ratio = math.exp(sum(math.log((x + 1e-4) / (y + 1e-4)) for x, y in zip(pa, pb)) / len(pa))
    w = sum(x < y - 1e-9 for x, y in zip(pa, pb))
    l = sum(x > y + 1e-9 for x, y in zip(pa, pb))
    p = wilcoxon(pa, pb).pvalue if any(abs(x - y) > 1e-12 for x, y in zip(pa, pb)) else float("nan")
    print(f"{a:4} vs {b:4}: {1 - ratio:+6.1%} better  wins/losses {w}/{l}  Wilcoxon p={p:.3g}")

# what kind of code was written
KINDS = [
    ("sub-MIP (LNS / local branching)", r"tools\.submip\("),
    ("local search (shift/swap/move)", r"shift|swap|local search|2-opt|relocat"),
    ("simulated annealing", r"anneal"),
    ("tabu", r"tabu"),
    ("Lagrangian", r"lagrang|subgradient|multiplier"),
    ("genetic / population", r"genetic|crossover|population|mutation"),
    ("greedy construction / regret", r"greedy|regret"),
    ("rounding of LP", r"round(ing)? (the )?lp|randomi[sz]ed rounding|lp rounding"),
]
print("\nshare of code decisions using each technique (code + explanation text):")
print(f"{'technique':34}" + "".join(f"{a:>8}" for a in ("A4", "A5", "A5L", "A5N", "A6b")))
for name, pat in KINDS:
    row = f"{name:34}"
    for a in ("A4", "A5", "A5L", "A5N", "A6b"):
        hs = [h for k in keys for h in R[k + (a,)]["history"] if h.get("kind") == "code"]
        n = sum(bool(re.search(pat, (h.get("code") or "") + " " + (h.get("reason") or ""), re.I))
                for h in hs)
        row += f"{100 * n / len(hs):7.0f}%"
    print(row)

print("\nA5N integrity: calls to private solver hooks, status, injected solutions accepted")
hs = [h for k in keys for h in R[k + ("A5N",)]["history"] if h.get("kind") == "code"]
print("  code mentioning _submip / pyscipopt / heurtools:",
      sum(bool(re.search(r"_submip|pyscipopt|heurtools", h.get("code") or "")) for h in hs))
print("  status:", dict(Counter(h["status"] for h in hs)))
inj = [i for k in keys for i in R[k + ("A5N",)]["injections"]]
print(f"  injections {len(inj)}, accepted by SCIP {sum(i['accepted'] for i in inj)}")
errs = Counter((h.get("error") or "")[:70] for h in hs if h["status"] == "error")
print("  errors:", errs.most_common(5))
