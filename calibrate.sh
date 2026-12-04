#!/bin/zsh
cd "$(dirname "$0")"
mkdir -p results/calib logs
for stem in instances/cflss/cflss_000 instances/cflss/cflss_001 instances/cflss_l/cflss_000 instances/cflss_l/cflss_001; do
  .venv/bin/python run.py --stem $stem --arm A0 --time 600 --out results/calib >> logs/calib.log 2>&1 &
done
wait
.venv/bin/python - <<'PY'
import json,glob
for f in sorted(glob.glob("results/calib/*.json")):
    r=json.load(open(f)); imp=r["improvements"]
    print(r["stem"], "final", round(r["primal"],1), "gap", f"{r['gap']:.2%}", "n_impr", len(imp),
          "last impr at", imp[-1][0] if imp else None, "| trajectory", [(t,round(v)) for t,v,s in imp][-6:])
PY
