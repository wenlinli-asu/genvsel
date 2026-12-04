"""One real LLM generate + select decision on a realistic snapshot (no full solve), then
execute the generated code for 20 s. Checks code validity, latency and tokens."""
import json, os, subprocess, sys, tempfile, time
from pyscipopt import Model
import policies
from llm import LLM

stem = sys.argv[1]
data = json.load(open(stem + ".json")); nl = open(stem + ".txt").read()
# build a realistic state: root LP + a mediocre incumbent from a 15 s SCIP run
m = Model(); m.hideOutput(); m.readProblem(stem + ".lp"); m.setParam("limits/time", 15)
m.optimize()
vs = {v.name: v for v in m.getVars()}
ints = [n for n, v in vs.items() if v.vtype() in ("BINARY", "INTEGER")]
best = m.getBestSol()
inc = {n: round(m.getSolVal(best, vs[n])) for n in ints}
r = Model(); r.hideOutput(); r.readProblem(stem + ".lp")
for v in r.getVars(): r.chgVarType(v, "C")
r.optimize(); rv = {v.name: v for v in r.getVars()}
root = {n: r.getVal(v) for n, v in rv.items()}
snap = dict(t=60, time_limit=300, primal=m.getObjVal(), dual=m.getDualbound(), gap=m.getGap(),
            nodes=m.getNNodes(), since_improve=20, root_lp_obj=r.getObjVal(),
            root_frac=sum(1 for n in ints if abs(root[n]-round(root[n])) > 1e-6), n_int=len(ints),
            improvements=[(15.0, m.getObjVal(), "scip")], incumbent=inc, incumbent_obj=m.getObjVal(),
            root_lp=root, history=[], nl=nl, data=data, heur_time=20)
llm = LLM()
t0 = time.time(); a_sel = policies.LLMSelect(llm).decide(snap); t1 = time.time()
print("SELECT:", {k: a_sel[k] for k in ("name", "params", "reason")}, f"{t1-t0:.1f}s")
t0 = time.time(); a_gen = policies.LLMGenerate(llm).decide(snap); t1 = time.time()
print("GENERATE idea:", a_gen["reason"][:300], f"\n  latency {t1-t0:.1f}s, code {len(a_gen['code'])} chars")
print("LLM usage:", llm.usage())
wd = tempfile.mkdtemp()
ctx = dict(root_lp=root, incumbent=inc, incumbent_obj=m.getObjVal(), time_limit=20, params={})
for k, v in {"ctx.json": ctx}.items(): json.dump(v, open(os.path.join(wd, k), "w"))
open(os.path.join(wd, "code.py"), "w").write(a_gen["code"])
json.dump(dict(lp_path=stem+".lp", data_path=stem+".json", ctx_path=wd+"/ctx.json", code_path=wd+"/code.py",
               out_path=wd+"/out.json", time_limit=20, seed=1), open(wd+"/job.json", "w"))
subprocess.run([sys.executable, "-I", "exec_heur.py", wd+"/job.json"], timeout=80)
out = json.load(open(wd+"/out.json"))
print("EXEC:", out["status"], "obj", out["obj"], "incumbent", m.getObjVal(), "runtime", out["runtime"], "error", out.get("error"))
open("/tmp/genvsel_gen_example.py", "w").write(a_gen["code"])
