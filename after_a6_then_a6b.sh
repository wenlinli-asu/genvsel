#!/bin/zsh
# Wait for the A6 pass, then: (1) check SCIP is invariant to the v*/c* renaming,
# (2) A6b smoke test, (3) the 30 A6b runs. Stops at the first failed check.
cd "${0:A:h}"
while pgrep -f run_main.sh >/dev/null; do sleep 60; done
echo "A6 pass done $(date)"

.venv/bin/python - <<'EOF' || { echo "STOP: renaming changes SCIP behaviour"; exit 1; }
import sys
from pyscipopt import Model
ok = True
for inst in ("cflss_000", "cflss_005"):
    out = []
    for d in ("cflss_main", "cflss_main_anon"):
        m = Model(); m.hideOutput(); m.readProblem(f"instances/{d}/{inst}.lp")
        m.setParam("limits/nodes", 5); m.setParam("limits/time", 900)
        m.optimize()
        out.append((round(m.getPrimalbound(), 4), round(m.getDualbound(), 4), m.getNNodes(),
                    m.getNLPIterations(), m.getNSolsFound()))
    same = out[0] == out[1]
    ok &= same
    print("invariance", inst, out, "IDENTICAL" if same else "DIFFERENT", flush=True)
sys.exit(0 if ok else 1)
EOF

eval "$(grep '^export ASU_CREATEAI_TOKEN=' ~/.zshrc | tail -1)"
export LLM_BACKEND=asu LLM_MODEL=aws/claude5_5_opus
rm -rf results/a6b_smoke
.venv/bin/python run.py --stem instances/cflss_main/cflss_000 --arm A6b --time 150 --heur_time 60 \
    --min_cycle 10 --pipeline 1 --seed 0 --out results/a6b_smoke || { echo "STOP: A6b smoke run failed"; exit 1; }
.venv/bin/python - <<'EOF' || { echo "STOP: A6b smoke produced no working code"; exit 1; }
import glob, json, sys
r = json.load(open(glob.glob("results/a6b_smoke/*A6b*.json")[0]))
hs = [h for h in r["history"] if h.get("kind") == "code"]
for h in hs:
    print("smoke", h["t"], h["status"], h.get("obj"), h.get("improved_incumbent"), h.get("error"),
          "|", (h.get("reason") or "")[:200], flush=True)
sys.exit(0 if any(h["status"] in ("ok", "no_solution") for h in hs) else 1)
EOF

echo "A6b main start $(date)"
ARMS="A6b" caffeinate -i ./run_main.sh > results/a6b_main.log 2>&1
echo "A6b pass finished $(date)"
.venv/bin/python move_disturbed.py results/main results/main_invalid_sleep
echo "invalid_llm: $(ls results/main_invalid_llm 2>/dev/null | wc -l)"
echo "A6 $(ls results/main | grep -c '__A6__')  A6b $(ls results/main | grep -c '__A6b__')"
