"""Split A6b's advantage into 'starts earlier / decides faster' vs 'better code'.

python split_a6b.py results/main
1. latency: LLM decide time and first heuristic launch per arm
2. head-start removed: delay A6b's first launch to the rival's (paired per instance/seed),
   harsh = delay everything after it, lenient = delay only injected solutions; recompute PI
3. per-decision quality at matched state: improvement rate and gain per code decision,
   binned by the primal gap at launch time
"""
import glob, json, math, os, sys, statistics as st
from collections import defaultdict
from scipy.stats import wilcoxon
from analyze import primal_integral, primal_gap, sgm

D = sys.argv[1]
ARMS = ("A4", "A5", "A6", "A8", "A6b")
runs = [json.load(open(f)) for f in glob.glob(os.path.join(D, "*.json"))]
runs = [r for r in runs if r.get("slept_s", 0) <= 5 and r["wall"] <= r["time_limit"] + 30]
ref = defaultdict(lambda: math.inf)
for r in runs:
    ref[r["stem"]] = min(ref[r["stem"]], r["primal"])
R = {(os.path.basename(r["stem"]), r["seed"], r["arm"]): r for r in runs}
keys = sorted({(k[0], k[1]) for k in R})
code = lambda r: [h for h in r["history"] if h.get("kind") == "code"]

def first_launch(r):
    ts = [h["t_launch"] for h in code(r) if h.get("t_launch") is not None]
    return min(ts) if ts else r["time_limit"]

print("1. Speed")
print(f"{'arm':4} {'decide_s median':>16} {'decide_s mean':>14} {'first launch median':>20} {'code decisions':>15}")
for a in ARMS:
    ds = [h["decide_s"] for k in keys for h in code(R[k + (a,)]) if h.get("decide_s") is not None]
    fl = [first_launch(R[k + (a,)]) for k in keys]
    print(f"{a:4} {st.median(ds):16.1f} {st.mean(ds):14.1f} {st.median(fl):20.1f} {len(ds):15d}")

def pi(r, imps=None):
    return primal_integral(imps if imps is not None else r["improvements"], ref[r["stem"]], r["time_limit"])

def delayed(r, t0, delta):
    """A6b trajectory with everything from its first launch on pushed back by delta seconds."""
    T = r["time_limit"]
    out = [x for x in r["improvements"] if x[0] < t0]
    out += [[t + delta, v, s] for t, v, s in r["improvements"] if t >= t0 and t + delta <= T]
    return sorted(out)


def delayed_injected(r, delta):
    """Only the LLM-injected solutions are pushed back; SCIP's own finds stay where they were."""
    T = r["time_limit"]
    ev = sorted([x for x in r["improvements"] if x[2] == "scip"] +
                [[t + delta, v, s] for t, v, s in r["improvements"] if s != "scip" and t + delta <= T])
    out, best = [], float("inf")
    for t, v, s in ev:
        if v < best - 1e-9:
            best = v; out.append([t, v, s])
    return out

def paired(pa, pb):
    ratio = math.exp(sum(math.log((x + 1e-4) / (y + 1e-4)) for x, y in zip(pa, pb)) / len(pa))
    w = sum(x < y - 1e-9 for x, y in zip(pa, pb)); l = sum(x > y + 1e-9 for x, y in zip(pa, pb))
    return ratio, w, l, wilcoxon(pa, pb).pvalue

print("\n2. Head start removed: A6b delayed so its first heuristic launches when the rival's did")
print("   harsh: everything after A6b's first launch is delayed (also SCIP's own finds)")
print("   lenient: only A6b's injected solutions are delayed")
for b in ("A5", "A6", "A4", "A8"):
    raw, d1, d2 = [], [], []
    for k in keys:
        x, y = R[k + ("A6b",)], R[k + (b,)]
        t0 = first_launch(x)
        dl = max(0.0, first_launch(y) - t0)
        raw.append((pi(x), pi(y)))
        d1.append((pi(x, delayed(x, t0, dl)), pi(y)))
        d2.append((pi(x, delayed_injected(x, dl)), pi(y)))
    for name, pairs in (("as run", raw), ("aligned, harsh", d1), ("aligned, lenient", d2)):
        r_, w, l, p = paired([a for a, _ in pairs], [c for _, c in pairs])
        print(f"   A6b vs {b:3} {name:22}: {1 - r_:+6.1%}  wins/losses {w:2d}/{l:2d}  p={p:.3g}")

print("\n3. Per code decision, at matched state (primal gap to best-known at launch)")
bins = [(0, 0.002), (0.002, 0.005), (0.005, 0.01), (0.01, 0.03), (0.03, 1.01)]
rows = defaultdict(lambda: defaultdict(list))
for k in keys:
    for a in ARMS:
        r = R[k + (a,)]
        for h in code(r):
            tl = h.get("t_launch")
            if tl is None:
                continue
            inc = min([v for t, v, _ in r["improvements"] if t <= tl], default=None)
            if inc is None:
                continue
            g = primal_gap(inc, ref[r["stem"]])
            o = h.get("obj")
            gain = max(0.0, (inc - o) / abs(inc)) if (o is not None and h["status"] in ("ok",)) else 0.0
            for lo, hi in bins:
                if lo <= g < hi:
                    rows[(lo, hi)][a].append((gain > 1e-9, gain, h["status"] == "ok"))
print(f"{'gap at launch':>16} " + "".join(f"{a:>22}" for a in ARMS))
print(f"{'':16} " + "".join(f"{'n  impr%  gain%  ok%':>22}" for a in ARMS))
for b in bins:
    line = f"{f'[{b[0]:.3f},{b[1]:.3f})':>16} "
    for a in ARMS:
        xs = rows[b][a]
        if not xs:
            line += f"{'-':>22}"; continue
        n = len(xs); ir = 100 * sum(x[0] for x in xs) / n
        gm = 100 * st.mean(x[1] for x in xs); ok = 100 * sum(x[2] for x in xs) / n
        line += f"{n:>6d} {ir:5.1f} {gm:6.3f} {ok:4.0f}"
    print(line)
