"""Executor subprocess: runs one heuristic (menu or generated) and writes its result.

python -I exec_heur.py <job.json>
job.json: {lp_path, data_path, ctx_path, code_path, out_path, time_limit, seed}
"""
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from heurtools import Tools  # noqa: E402


def main():
    job = json.load(open(sys.argv[1]))
    out = {"status": "error", "obj": None, "assignment": None, "error": None, "runtime": None}
    t0 = time.time()
    try:
        data = json.load(open(job["data_path"]))
        ctx = json.load(open(job["ctx_path"]))
        code = open(job["code_path"]).read()
        no_sub = job.get("no_submip", False)
        tools = Tools(job["lp_path"], job["time_limit"], seed=job.get("seed", 0), no_submip=no_sub)
        ns = {"__name__": "heuristic_module"}
        if no_sub:  # A5N: generated code may not reach a MILP solver
            import builtins
            real_import = builtins.__import__

            def guarded(name, *a, **k):
                if name.split(".")[0] in ("pyscipopt", "heurtools", "subprocess", "os", "sys"):
                    raise ImportError(f"import of {name} is not allowed in this run")
                return real_import(name, *a, **k)
            ns["__builtins__"] = dict(vars(builtins), __import__=guarded)
        exec(compile(code, "heuristic.py", "exec"), ns)
        if "heuristic" not in ns:
            raise RuntimeError("code does not define heuristic(data, ctx, tools)")
        res = ns["heuristic"](data, ctx, tools)
        if not isinstance(res, dict) or not res:
            out["status"] = "no_solution"
        else:
            res = {k: float(v) for k, v in res.items()}
            missing = [k for k in tools.all_vars if k not in res]
            if missing:
                ints = {k: round(v) for k, v in res.items() if k in set(tools.int_vars)}
                obj, full = tools.complete(ints, time_limit=max(1.0, tools.time_left()))
                if full is None:
                    out["status"] = "completion_failed"
                else:
                    out.update(status="ok", obj=obj, assignment=full)
            else:
                out.update(status="ok", obj=tools.objective(res), assignment=res)
    except Exception as e:  # report errors back to the policy (LLM sees them)
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()[-2000:]
    out["runtime"] = round(time.time() - t0, 2)
    json.dump(out, open(job["out_path"], "w"))


if __name__ == "__main__":
    main()
