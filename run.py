"""Run one (instance, arm, seed): SCIP solves on the main core; a controller thread asks the
arm's policy for an action, runs it on a second core in a subprocess, and injects any improving
solution into the running solve.

python run.py --stem instances/cfl_medium/cfl_000 --arm A4 --time 600 --seed 0 --out results/
"""
import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time

from pyscipopt import (Model, Eventhdlr, Heur, SCIP_EVENTTYPE, SCIP_RESULT, SCIP_HEURTIMING,
                       SCIP_STAGE, SCIP_LPSOLSTAT)

from menu import MENU
from policies import make_policy

HERE = os.path.dirname(os.path.abspath(__file__))


class State:
    def __init__(self):
        self.lock = threading.RLock()
        self.t = 0.0
        self.primal = None
        self.dual = -1e20
        self.gap = 1e20
        self.nodes = 0
        self.root_lp = None
        self.root_lp_obj = None
        self.incumbent = None
        self.incumbent_obj = None
        self.improvements = []  # (t, obj, source)
        self.last_improve_t = 0.0
        self.inbox = queue.Queue()
        self.pending_inject = {}  # obj -> label, to attribute BESTSOLFOUND events
        self.done = threading.Event()
        self.inject_log = []


class Telemetry(Eventhdlr):
    def __init__(self, st, int_vars, all_vars):
        self.st, self.int_vars, self.all_vars = st, int_vars, all_vars

    def eventinit(self):
        self.model.catchEvent(SCIP_EVENTTYPE.BESTSOLFOUND, self)
        self.model.catchEvent(SCIP_EVENTTYPE.NODESOLVED, self)
        self.model.catchEvent(SCIP_EVENTTYPE.FIRSTLPSOLVED, self)
        self.model.catchEvent(SCIP_EVENTTYPE.LPSOLVED, self)
        self.root_final = False

    def eventexec(self, event):
        m, st = self.model, self.st
        if m.getStage() != SCIP_STAGE.SOLVING:
            return
        t = m.getSolvingTime()
        etype = event.getType()
        if etype == SCIP_EVENTTYPE.LPSOLVED:
            # Inject as soon as SCIP gives us control (the root node can run for minutes without
            # calling heuristics). Never from inside BESTSOLFOUND (nested primal-bound update ->
            # "invalid increase in upper bound"), and never during probing / diving.
            if (not st.inbox.empty() and not m.inProbing() and not m.inRepropagation()
                    and m.getCurrentNode() is not None and m.getCurrentNode().getDepth() == 0):
                drain_inbox(m, st, self.all_vars, None, "event")
            return
        with st.lock:
            st.t, st.nodes = t, m.getNNodes()
            st.dual, st.gap = m.getDualbound(), m.getGap()
            if etype == SCIP_EVENTTYPE.BESTSOLFOUND:
                sol = m.getBestSol()
                obj = m.getSolObjVal(sol)
                if st.primal is None or obj < st.primal - 1e-9:
                    src = "scip"
                    for o, lab in list(st.pending_inject.items()):
                        if abs(o - obj) <= 1e-6 * max(1.0, abs(obj)):
                            src = lab
                    st.primal = obj
                    st.improvements.append((round(t, 2), obj, src))
                    st.last_improve_t = t
                    st.incumbent = {n: round(m.getSolVal(sol, v)) for n, v in self.int_vars.items()}
                    st.incumbent_obj = obj
            elif (not self.root_final and m.getCurrentNode() is not None
                  and m.getCurrentNode().getDepth() == 0
                  and m.getLPSolstat() == SCIP_LPSOLSTAT.OPTIMAL
                  and (etype == SCIP_EVENTTYPE.FIRSTLPSOLVED and st.root_lp is None
                       or etype == SCIP_EVENTTYPE.NODESOLVED)):
                # first root LP (before cuts) as soon as it exists; refreshed once the root
                # node is finished (after cuts)
                st.root_lp = {n: m.getSolVal(None, v) for n, v in self.all_vars.items()}
                st.root_lp_obj = m.getLPObjVal()
                st.root_lp_t = round(t, 2)
                self.root_final = etype == SCIP_EVENTTYPE.NODESOLVED


def drain_inbox(model, st, all_vars, heur, via):
    found = False
    while not st.inbox.empty():
        assignment, label, obj = st.inbox.get()
        with st.lock:
            st.pending_inject[obj] = label
        sol = model.createOrigSol(heur)
        for n, val in assignment.items():
            if n in all_vars:
                model.setSolVal(sol, all_vars[n], val)
        ok = model.trySol(sol, free=True)
        st.inject_log.append(dict(t=round(model.getSolvingTime(), 2), label=label, obj=obj,
                                  accepted=bool(ok), via=via))
        found = found or ok
    return found


class Inject(Heur):
    def __init__(self, st, all_vars):
        self.st, self.all_vars = st, all_vars

    def heurexec(self, heurtiming, nodeinfeasible):
        found = drain_inbox(self.model, self.st, self.all_vars, self, "heur")
        return {"result": SCIP_RESULT.FOUNDSOL if found else SCIP_RESULT.DIDNOTFIND}


def snapshot(st, args, nl, data, n_int):
    with st.lock:
        frac = None
        if st.root_lp is not None:
            frac = sum(1 for k in st.int_names if abs(st.root_lp[k] - round(st.root_lp[k])) > 1e-6)
        t_now = time.time() - st.t0  # wall clock: SCIP events can be silent for a long root
        return dict(t=t_now, time_limit=args.time, primal=st.primal, dual=st.dual, gap=st.gap,
                    nodes=st.nodes, since_improve=t_now - st.last_improve_t,
                    root_lp_obj=st.root_lp_obj, root_frac=frac, n_int=n_int,
                    improvements=list(st.improvements), incumbent=st.incumbent,
                    incumbent_obj=st.incumbent_obj, root_lp=st.root_lp,
                    history=[dict(h) for h in st.history], nl=nl, data=data, heur_time=args.heur_time)


def controller(st, args, policy, nl, data, n_int, workdir):
    """Decide -> execute loop. With --pipeline 1 the policy (LLM) already decides the NEXT action
    while the current heuristic runs, so LLM latency does not leave the worker core idle; the
    price is that the next decision sees the current action only as 'running'."""
    from concurrent.futures import ThreadPoolExecutor
    # wait for the root LP (or 60 s) before the first decision, so every arm sees the same inputs
    t_wait = time.time()
    while not st.done.is_set() and st.root_lp is None and time.time() - t_wait < 60:
        time.sleep(0.2)
    pool = ThreadPoolExecutor(max_workers=1)

    def start_decision():
        snap = snapshot(st, args, nl, data, n_int)
        if args.time - snap["t"] < args.heur_time / 2 or st.done.is_set():
            return None
        return pool.submit(policy.decide, snap), snap, time.time()

    k, last_launch = 0, 0.0
    pending = start_decision()
    while pending is not None and not st.done.is_set():
        fut, snap, t_dec = pending
        while not fut.done() and not st.done.is_set():
            time.sleep(0.1)
        if st.done.is_set():
            break
        rec = dict(t=round(snap["t"], 1), decide_s=round(time.time() - t_dec, 1))
        try:
            action = fut.result()
        except Exception as e:
            action = None
            rec.update(status="policy_error", error=f"{type(e).__name__}: {e}")
        if action is None:
            if "status" not in rec:
                if policy.name == "idle":
                    break
                rec["status"] = "no_action"
            st.history.append(rec)
            time.sleep(2)
            pending = start_decision()
            continue
        # every launch is at least min_cycle seconds after the previous one (same for all arms)
        while not st.done.is_set() and time.time() - last_launch < args.min_cycle:
            time.sleep(0.2)
        k += 1
        if action["kind"] == "menu":
            code = MENU[action["name"]]["code"]
            rec.update(kind="menu", name=action["name"], params=action.get("params", {}),
                       label=f"menu:{action['name']}{action.get('params') or ''}")
        else:
            code = action["code"]
            rec.update(kind="code", code=code, label=f"gen#{k}")
            if action.get("base"):
                rec["base"] = action["base"]
        rec["reason"] = action.get("reason")
        snap2 = snapshot(st, args, nl, data, n_int)  # freshest incumbent at launch time
        rec["t_launch"] = round(snap2["t"], 1)
        ctx = dict(root_lp=snap2["root_lp"], incumbent=snap2["incumbent"],
                   incumbent_obj=snap2["incumbent_obj"], time_limit=args.heur_time,
                   params=action.get("params", {}))
        paths = {p: os.path.join(workdir, f"{p}_{k}.json") for p in ("ctx", "out", "job")}
        paths["code"] = os.path.join(workdir, f"code_{k}.py")
        json.dump(ctx, open(paths["ctx"], "w"))
        open(paths["code"], "w").write(code)
        json.dump(dict(lp_path=args.lp_path, data_path=args.data_path,
                       ctx_path=paths["ctx"], code_path=paths["code"], out_path=paths["out"],
                       time_limit=args.heur_time, seed=args.seed * 1000 + k,
                       no_submip=args.arm == "A5N"), open(paths["job"], "w"))
        rec["status"] = "running"
        with st.lock:
            st.history.append(rec)
        last_launch = time.time()
        if args.pipeline:
            pending = start_decision()  # think about the next action while this one runs
        try:
            proc = subprocess.Popen([sys.executable, "-I", os.path.join(HERE, "exec_heur.py"),
                                     paths["job"]], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            st.proc = proc
            while proc.poll() is None:
                if st.done.is_set() or time.time() - last_launch > args.heur_time + 30:
                    proc.kill()
                    break
                time.sleep(0.1)
            out = json.load(open(paths["out"])) if os.path.exists(paths["out"]) else \
                {"status": "killed", "error": "timeout or solve finished"}
        except Exception as e:
            out = {"status": "exec_error", "error": repr(e)}
        with st.lock:
            cur = st.primal
            improved = out.get("status") == "ok" and out.get("obj") is not None and \
                (cur is None or out["obj"] < cur - 1e-9)
            rec.update(status=out.get("status"), obj=out.get("obj"), runtime=out.get("runtime"),
                       error=out.get("error"), improved_incumbent=bool(improved))
        if improved:
            st.inbox.put((out["assignment"], rec["label"], out["obj"]))
        if not args.pipeline:
            pending = start_decision()
    pool.shutdown(wait=False, cancel_futures=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--time", type=float, default=600)
    ap.add_argument("--heur_time", type=float, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_cycle", type=float, default=10.0)
    ap.add_argument("--pipeline", type=int, default=1)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data = json.load(open(args.stem + ".json"))
    nl = open(args.stem + ".txt").read()
    args.data_path = args.stem + ".json"
    args.lp_path = args.stem + ".lp"
    if args.arm == "A6b":
        # structure-blind: variables/constraints renamed v*/c* (same order, see make_anon_lp.py),
        # no data, no NL. The result keeps the original stem so it pairs with the other arms.
        anon = os.path.join(os.path.dirname(args.stem) + "_anon", os.path.basename(args.stem))
        args.lp_path, args.data_path = anon + ".lp", anon + ".json"
        data, nl = {}, ""
    if args.arm == "A6":
        # fully anonymised view: no NL, no family name, no variable-meaning text, data fields
        # renamed d0, d1, ... (in file order). The generated code receives the same view.
        data = {f"d{i}": v for i, (k, v) in enumerate(
            (k, v) for k, v in data.items() if k not in ("family", "var_names"))}
        nl = ""
        fd, args.data_path = tempfile.mkstemp(suffix="_anon.json")
        with os.fdopen(fd, "w") as f:
            json.dump(data, f)
    if args.arm == "A5L":
        args.heur_time = 180.0  # same as A5 except a 3x longer budget per heuristic
    llm = None
    if args.arm in ("A2", "A4", "A5", "A5L", "A5N", "A6", "A6b", "A8"):
        from llm import LLM
        llm = LLM()
    policy = make_policy(args.arm, llm)

    m = Model()
    m.hideOutput()
    m.readProblem(args.lp_path)
    m.setParam("limits/time", args.time)
    m.setParam("parallel/maxnthreads", 1)
    m.setParam("randomization/randomseedshift", args.seed)
    all_vars = {v.name: v for v in m.getVars()}
    int_vars = {n: v for n, v in all_vars.items() if v.vtype() in ("BINARY", "INTEGER")}
    st = State()
    st.int_names = list(int_vars)
    st.history = []
    st.proc = None
    m.includeEventhdlr(Telemetry(st, int_vars, all_vars), "telemetry", "records solver state")
    m.includeHeur(Inject(st, all_vars), "inject", "injects external solutions", "Y",
                  priority=1000000, freq=1, freqofs=0, maxdepth=-1,
                  timingmask=(SCIP_HEURTIMING.BEFORENODE | SCIP_HEURTIMING.DURINGLPLOOP | SCIP_HEURTIMING.AFTERLPLOOP
                              | SCIP_HEURTIMING.AFTERLPNODE | SCIP_HEURTIMING.AFTERPSEUDONODE))

    workdir = tempfile.mkdtemp(prefix="genvsel_")
    th = threading.Thread(target=controller, args=(st, args, policy, nl, data, len(int_vars), workdir),
                          daemon=True)
    t0 = time.time()
    m0 = time.monotonic()  # on macOS this clock stops while the machine sleeps
    st.t0 = t0
    th.start()
    m.optimizeNogil()
    st.done.set()
    if st.proc is not None and st.proc.poll() is None:
        st.proc.kill()
    th.join(timeout=10)
    # per-run scratch (ctx/out/job/code files of every decision) is large; remove it
    shutil.rmtree(workdir, ignore_errors=True)
    if args.arm == "A6" and args.data_path.endswith("_anon.json"):
        os.remove(args.data_path)

    res = dict(stem=args.stem, arm=args.arm, seed=args.seed, time_limit=args.time,
               pipeline=args.pipeline,
               slept_s=round((time.time() - t0) - (time.monotonic() - m0), 1),
               heur_time=args.heur_time, wall=round(time.time() - t0, 1), status=m.getStatus(),
               primal=m.getPrimalbound(), dual=m.getDualbound(), gap=m.getGap(),
               nodes=m.getNNodes(), solve_time=m.getSolvingTime(),
               root_lp_t=getattr(st, "root_lp_t", None), root_lp_obj=st.root_lp_obj,
               improvements=st.improvements, injections=st.inject_log, history=st.history,
               llm=llm.usage() if llm else None)
    name = (f"{os.path.basename(os.path.dirname(args.stem))}-{os.path.basename(args.stem)}"
            f"__{args.arm}__s{args.seed}.json")
    n_pol_err = sum(1 for h in st.history if h.get("status") == "policy_error")
    if llm and n_pol_err > 0.5 * max(1, len(st.history)):
        # LLM unavailable (e.g. budget exhausted / 429): the run degenerated to plain SCIP.
        # Do not write it into the results dir, so the resumable runner redoes it later.
        bad = os.path.join(args.out + "_invalid_llm", name)
        os.makedirs(os.path.dirname(bad), exist_ok=True)
        json.dump(res, open(bad, "w"), indent=1)
        print(f"LLM FAILED in {n_pol_err}/{len(st.history)} decisions "
              f"({next((h['error'] for h in st.history if h.get('error')), '')[:120]}); "
              f"result moved to {bad}", file=sys.stderr)
        sys.exit(3)
    json.dump(res, open(os.path.join(args.out, name), "w"), indent=1)
    n_inj = sum(1 for _, _, s in st.improvements if s != "scip")
    print(f"{name}: status={res['status']} primal={res['primal']:.6g} gap={res['gap']:.4%} "
          f"actions={sum(1 for h in st.history if 'kind' in h)} injected_improvements={n_inj} "
          f"wall={res['wall']}s")


if __name__ == "__main__":
    main()
