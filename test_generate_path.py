"""Exercise the A4 (generate) code path end-to-end with a stub LLM that returns a hand-written
CFL heuristic, to check prompt building, code extraction, execution and injection."""
import json, sys, run, policies

REPLY = '''Greedy drop: start from facilities open in the incumbent, try closing the least useful ones.
```python
import numpy as np
def heuristic(data, ctx, tools):
    inc = ctx["incumbent"]
    if not inc:
        return None
    nf = data["n_facilities"]
    open_ = [j for j in range(nf) if inc[f"y_{j}"] > 0.5]
    lp = ctx["root_lp"] or {}
    open_.sort(key=lambda j: lp.get(f"y_{j}", 0))          # least LP support first
    best_obj, best = ctx["incumbent_obj"], None
    for j in open_[:8]:
        if tools.time_left() < 3:
            break
        fix = {f"y_{k}": (0 if k == j else (1 if k in open_ else 0)) for k in range(nf)}
        obj, sol = tools.complete(fix, time_limit=min(5, tools.time_left()))
        if sol is not None and obj < best_obj - 1e-9:
            best_obj, best = obj, sol
    return best
```'''

class StubLLM:
    calls = 0
    def __call__(self, system, user):
        self.calls += 1
        if self.calls == 1:
            open("/tmp/genvsel_prompt_example.txt", "w").write(system + "\n\n" + user)
        return REPLY
    def usage(self):
        return {"backend": "stub", "calls": self.calls}

orig = policies.make_policy
policies.make_policy = run.make_policy = lambda arm, llm=None: policies.LLMGenerate(StubLLM())
sys.argv = ["run.py", "--stem", "instances/cfl_medium/cfl_000", "--arm", "A4stub",
            "--time", "60", "--heur_time", "20", "--out", "results/test"]
run.main()
r = json.load(open("results/test/cfl_000__A4stub__s0.json"))
for h in r["history"]:
    print({k: h.get(k) for k in ("t", "label", "status", "obj", "improved_incumbent", "runtime", "error")})
print("improvements:", r["improvements"][-6:])
