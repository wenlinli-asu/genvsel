"""Tools available to every heuristic (menu or LLM-generated). Runs inside the executor
subprocess, never inside the main solver process.

A heuristic is Python source defining

    def heuristic(data, ctx, tools):
        ...
        return assignment   # dict var_name -> value; may cover only the integer variables

`data`  : the instance's structured data (dict, from <stem>.json)
`ctx`   : dict with keys
            root_lp        {var: value} LP relaxation at the root (all variables)
            incumbent      {var: value} best known solution, integer variables only (or None)
            incumbent_obj  float or None
            time_limit     seconds this heuristic may use in total
            params         dict of parameters chosen by the policy (menu arm) or {}
`tools` : an instance of Tools below
"""
import random
import time

from pyscipopt import Model, quicksum


class Tools:
    def __init__(self, lp_path, time_limit, seed=0, no_submip=False):
        self.lp_path = lp_path
        self._no_submip = no_submip
        self.deadline = time.time() + time_limit
        self.rng = random.Random(seed)
        m = Model()
        m.hideOutput()
        m.readProblem(lp_path)
        self.int_vars = [v.name for v in m.getVars() if v.vtype() in ("BINARY", "INTEGER")]
        self.all_vars = [v.name for v in m.getVars()]
        self._obj = {v.name: v.getObj() for v in m.getVars()}

    def time_left(self):
        return max(0.0, self.deadline - time.time())

    def objective(self, assignment):
        """Objective of a (complete) assignment."""
        return sum(self._obj[k] * v for k, v in assignment.items())

    def submip(self, fix=None, time_limit=None, extra_constraints=None, cutoff=None,
               lower_bounds=None, upper_bounds=None, emphasis_feasibility=False):
        """Solve the original MILP with some variables fixed / bounded / extra linear rows.

        fix: {var: value}; lower_bounds / upper_bounds: {var: bound}
        extra_constraints: list of ({var: coef}, sense, rhs) with sense in '<=', '>=', '=='
        cutoff: only accept solutions with objective strictly better than this (minimization)
        Returns (status, objective or None, full assignment dict or None).
        """
        if self._no_submip:
            raise RuntimeError("tools.submip is not available in this run")
        return self._submip(fix, time_limit, extra_constraints, cutoff, lower_bounds,
                            upper_bounds, emphasis_feasibility)

    def _submip(self, fix=None, time_limit=None, extra_constraints=None, cutoff=None,
                lower_bounds=None, upper_bounds=None, emphasis_feasibility=False):
        tl = self.time_left() if time_limit is None else min(time_limit, self.time_left())
        if tl < 0.2:
            return ("no_time", None, None)
        m = Model()
        m.hideOutput()
        m.readProblem(self.lp_path)
        m.setParam("limits/time", tl)
        m.setParam("parallel/maxnthreads", 1)
        m.setParam("randomization/randomseedshift", self.rng.randint(0, 10_000))
        if emphasis_feasibility:
            from pyscipopt import SCIP_PARAMEMPHASIS
            m.setEmphasis(SCIP_PARAMEMPHASIS.FEASIBILITY)
        vs = {v.name: v for v in m.getVars()}
        for k, val in (fix or {}).items():
            m.fixVar(vs[k], val)
        for k, val in (lower_bounds or {}).items():
            m.chgVarLb(vs[k], val)
        for k, val in (upper_bounds or {}).items():
            m.chgVarUb(vs[k], val)
        for idx, (coefs, sense, rhs) in enumerate(extra_constraints or []):
            expr = quicksum(c * vs[k] for k, c in coefs.items())
            if sense == "<=":
                m.addCons(expr <= rhs, name=f"extra_{idx}")
            elif sense == ">=":
                m.addCons(expr >= rhs, name=f"extra_{idx}")
            else:
                m.addCons(expr == rhs, name=f"extra_{idx}")
        if cutoff is not None:
            m.setObjlimit(cutoff - 1e-6)
        m.optimize()
        if m.getNSols() == 0:
            return (m.getStatus(), None, None)
        best = m.getBestSol()
        sol = {k: m.getSolVal(best, v) for k, v in vs.items()}
        return (m.getStatus(), m.getSolObjVal(best), sol)

    def complete(self, int_assignment, time_limit=None):
        """Fix the given integer variables and solve for the rest. Returns (obj, assignment)."""
        if self._no_submip:
            missing = set(self.int_vars) - set(int_assignment)
            if missing:
                raise RuntimeError(f"tools.complete needs every integer variable; {len(missing)} missing")
        st, obj, sol = self._submip(fix=int_assignment, time_limit=time_limit)
        return obj, sol
