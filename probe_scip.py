"""Probe: can we (1) read telemetry + root LP solution from an event handler, (2) inject an
original-space solution from a heuristic plugin mid-solve, (3) run a Python thread while SCIP
solves (optimizeNogil)? Set cover greedy is used as the injected solution."""
import json
import sys
import threading
import time
import queue

from pyscipopt import Model, Eventhdlr, Heur, SCIP_EVENTTYPE, SCIP_RESULT, SCIP_HEURTIMING

stem = sys.argv[1]
tlim = float(sys.argv[2]) if len(sys.argv) > 2 else 30
data = json.load(open(stem + ".json"))

m = Model()
m.hideOutput()
m.readProblem(stem + ".lp")
m.setParam("limits/time", tlim)
m.setParam("parallel/maxnthreads", 1)
orig_vars = {v.name: v for v in m.getVars()}
log = []
inbox = queue.Queue()
root_lp = {}


class Tele(Eventhdlr):
    def eventinit(self):
        self.model.catchEvent(SCIP_EVENTTYPE.BESTSOLFOUND, self)
        self.model.catchEvent(SCIP_EVENTTYPE.NODESOLVED, self)
        self.last = -1

    def eventexec(self, event):
        mdl = self.model
        t = mdl.getSolvingTime()
        if not root_lp and mdl.getCurrentNode() is not None and mdl.getCurrentNode().getDepth() == 0:
            try:
                for n, v in orig_vars.items():
                    root_lp[n] = mdl.getSolVal(None, v)
                root_lp["_ok"] = 1
            except Exception as e:  # record failure mode
                root_lp["_err"] = repr(e)
        if event.getType() == SCIP_EVENTTYPE.BESTSOLFOUND or t - self.last > 2:
            self.last = t
            log.append(dict(t=round(t, 2), primal=mdl.getPrimalbound(), dual=mdl.getDualbound(),
                            gap=mdl.getGap(), nodes=mdl.getNNodes(), ev=str(event.getType())))


class Inject(Heur):
    def heurexec(self, heurtiming, nodeinfeasible):
        found = False
        while not inbox.empty():
            sol_vals, tag = inbox.get()
            sol = self.model.createOrigSol(self)
            for n, val in sol_vals.items():
                self.model.setSolVal(sol, orig_vars[n], val)
            ok = self.model.trySol(sol, free=True)
            log.append(dict(t=round(self.model.getSolvingTime(), 2), inject=tag, accepted=bool(ok)))
            found = found or ok
        return {"result": SCIP_RESULT.FOUNDSOL if found else SCIP_RESULT.DIDNOTFIND}


m.includeEventhdlr(Tele(), "tele", "telemetry")
m.includeHeur(Inject(), "inject", "external solutions", "Y", priority=1000000, freq=1,
              freqofs=0, maxdepth=-1, timingmask=SCIP_HEURTIMING.AFTERLPNODE | SCIP_HEURTIMING.AFTERPSEUDONODE)


def greedy_setcover():
    cost = data["set_cost"]
    uncovered = set(range(data["n_elements"]))
    sets_of = {}
    for i, cols in enumerate(data["element_covered_by"]):
        for j in cols:
            sets_of.setdefault(j, []).append(i)
    chosen = set()
    while uncovered:
        j = min(sets_of, key=lambda j: cost[j] / max(1e-9, len(uncovered.intersection(sets_of[j]))))
        chosen.add(j)
        uncovered -= set(sets_of[j])
    return {f"x_{j}": (1.0 if j in chosen else 0.0) for j in range(data["n_sets"])}


def worker():
    time.sleep(1.0)
    log.append(dict(worker_alive_at=round(time.time() - t0, 2)))
    s = greedy_setcover()
    inbox.put((s, "greedy"))
    bad = dict(s); bad = {k: 0.0 for k in bad}
    inbox.put((bad, "all_zero_infeasible"))


t0 = time.time()
th = threading.Thread(target=worker, daemon=True)
th.start()
m.optimizeNogil()
print("status", m.getStatus(), "time", round(time.time() - t0, 1), "obj", m.getObjVal(),
      "gap", m.getGap(), "nodes", m.getNNodes())
print("root_lp keys", len(root_lp), "err", root_lp.get("_err"), "sample",
      {k: root_lp[k] for k in list(root_lp)[:3]})
for r in log[:40]:
    print(r)
