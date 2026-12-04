"""Summarise results: primal integral (lower is better), final gap, who found improvements.

python analyze.py results/pilot
The reference value per instance is the best primal bound seen in ANY run of that instance.
"""
import glob
import json
import math
import os
import sys
from collections import defaultdict


def primal_gap(v, ref):
    if v is None:
        return 1.0
    if abs(v - ref) < 1e-9:
        return 0.0
    if v * ref < 0:
        return 1.0
    return abs(v - ref) / max(abs(v), abs(ref))


def primal_integral(improvements, ref, T):
    """Integral of the primal gap function over [0, T], divided by T (0 = optimal at t=0)."""
    total, last_t, last_v = 0.0, 0.0, None
    for t, v, _ in improvements:
        t = min(t, T)
        total += primal_gap(last_v, ref) * (t - last_t)
        last_t, last_v = t, v
    total += primal_gap(last_v, ref) * (T - last_t)
    return total / T


def sgm(xs, shift=0.01):
    return math.exp(sum(math.log(x + shift) for x in xs) / len(xs)) - shift


def main(d):
    runs = [json.load(open(f)) for f in glob.glob(os.path.join(d, "*.json"))]
    ref = defaultdict(lambda: math.inf)
    for r in runs:
        ref[r["stem"]] = min(ref[r["stem"]], r["primal"])
    by_arm = defaultdict(list)
    for r in runs:
        pi = primal_integral(r["improvements"], ref[r["stem"]], r["time_limit"])
        inj = sum(1 for _, _, s in r["improvements"] if s != "scip")
        acts = [h for h in r["history"] if "kind" in h]
        errs = sum(1 for h in acts if h.get("status") not in ("ok", "no_solution"))
        by_arm[r["arm"]].append(dict(stem=os.path.basename(r["stem"]), pi=pi, gap=r["gap"],
                                     primal=r["primal"], inj=inj, acts=len(acts), errs=errs,
                                     llm=r.get("llm")))
    print(f"{'arm':6} {'n':>3} {'primal-integral(SGM)':>21} {'mean final gap':>15} "
          f"{'injected impr.':>15} {'actions':>8} {'failed':>7}")
    for arm in sorted(by_arm):
        rs = by_arm[arm]
        print(f"{arm:6} {len(rs):3d} {sgm([x['pi'] for x in rs]):21.5f} "
              f"{sum(x['gap'] for x in rs) / len(rs):15.4%} {sum(x['inj'] for x in rs):15d} "
              f"{sum(x['acts'] for x in rs):8d} {sum(x['errs'] for x in rs):7d}")
    print("\nper instance primal integral:")
    stems = sorted({x["stem"] for rs in by_arm.values() for x in rs})
    print(f"{'instance':18}" + "".join(f"{a:>10}" for a in sorted(by_arm)))
    for s in stems:
        row = f"{s:18}"
        for a in sorted(by_arm):
            v = [x["pi"] for x in by_arm[a] if x["stem"] == s]
            row += f"{(sum(v) / len(v)) if v else float('nan'):10.5f}"
        print(row)


if __name__ == "__main__":
    main(sys.argv[1])
