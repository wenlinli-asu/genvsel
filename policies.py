"""Policies decide what the worker core runs next. Every policy returns an action dict:
  {"kind": "menu", "name": <menu key>, "params": {...}}      -> run a fixed menu heuristic
  {"kind": "code", "code": <python source>}                    -> run newly generated code
  None                                                         -> do nothing this round

Arms (see README):
  A0  idle            default SCIP, worker core unused
  A0w worker_lns      default SCIP + worker always runs random_lns (no LLM; controls for the extra core)
  A7  rule_select     hand-written rule picks from the menu (no LLM)
  A2  llm_select      LLM picks from the menu           } identical prompt context;
  A4  llm_generate    LLM writes new heuristic code     } only the output space differs
  A5  llm_generate_nonl   A4 without the natural-language description
  A6  llm_generate_anon   A5 plus anonymised data: no family name, no variable-meaning text,
                      data fields renamed d0, d1, ... (run.py builds the view; same prompt as A5)
  A6b llm_generate_blind  structure-blind: no data at all and variables renamed v0, v1, ...;
                      the LLM sees only the generic MILP through tools and the solver state
  A5L A5 with 180 s per heuristic instead of 60 s (does the time budget steer it to LNS?)
  A5N A5 with no MILP solver access: tools.submip removed, tools.complete needs every integer
      variable, pyscipopt import blocked (does the sub-MIP tool steer it to LNS?)
  A8  llm_adapt       LLM picks a menu heuristic and returns a modified version of its code
                      (between A2 and A4; HeuriGuide's "strategy adapter")
"""
import json
import re

from menu import MENU, menu_text

SYSTEM = ("You are an expert in mixed-integer programming and primal heuristics. You are "
          "helping a MILP solver (SCIP) that is running right now on one instance. A spare CPU "
          "core is available to you: whatever heuristic you choose runs there, and any solution "
          "it finds is injected into the running solver. Your goal is to lower the solver's "
          "primal bound (minimization) as early as possible.")

TOOLS_DOC = '''Heuristic contract (Python):
    def heuristic(data, ctx, tools):
        return assignment   # dict var_name -> value, at least all integer variables; or None
- data: the instance data dict (fields listed above; full arrays, not truncated)
- ctx["root_lp"]: {var: value} root LP relaxation solution, all variables (may be None)
- ctx["incumbent"]: {var: value} best known solution, integer variables only (may be None)
- ctx["incumbent_obj"]: its objective (or None); ctx["time_limit"]: seconds you may use
- ctx["params"]: {} for generated code
- tools.int_vars / tools.all_vars: lists of variable names
- tools.time_left(): seconds remaining; stop well before it reaches 0
- tools.objective(full_assignment): objective value
- tools.submip(fix=None, time_limit=None, extra_constraints=None, cutoff=None,
               lower_bounds=None, upper_bounds=None, emphasis_feasibility=False)
      solves the ORIGINAL MILP with variables fixed/bounded and extra rows
      ({var: coef}, "<="|">="|"==", rhs); cutoff = only accept objective < cutoff.
      returns (status, obj or None, full assignment or None). Each call re-reads the model
      (~0.5-2 s overhead), so prefer few, well-chosen sub-MIPs.
- tools.complete(int_assignment): fix integers, solve for the continuous rest -> (obj, assignment)
- tools.rng: a random.Random instance
If you return only integer variables, continuous ones are completed automatically.
Allowed imports: numpy, math, random, heapq, itertools, collections, time. No file or network I/O.'''

# A5N: same contract without any MILP solver access.
TOOLS_DOC_NOSUB = (TOOLS_DOC
    .replace(TOOLS_DOC[TOOLS_DOC.index("- tools.submip("):TOOLS_DOC.index("- tools.complete(")], "")
    .replace("- tools.complete(int_assignment): fix integers, solve for the continuous rest -> (obj, assignment)",
             "- tools.complete(int_assignment): given a value for EVERY integer variable, solves for the\n"
             "      continuous rest -> (obj, assignment); obj is None if that assignment is infeasible")
    + "\nNo MILP solver is available in this run: there is no tools.submip and pyscipopt cannot be "
      "imported. Any search must be written by you.")


def data_summary(data):
    parts = []
    for k, v in data.items():
        if isinstance(v, list):
            shape = [len(v)]
            if v and isinstance(v[0], list):
                shape.append(f"~{len(v[0])}")
            parts.append(f"{k}: list shape {shape}")
        elif isinstance(v, dict):
            parts.append(f"{k}: {json.dumps(v)}")
        else:
            parts.append(f"{k}: {v}")
    return "\n".join(parts)


def context_text(snap, include_nl=True):
    lines = []
    if include_nl:
        lines += ["## Problem description", snap["nl"], ""]
    lines += ["## Instance data fields",
              data_summary(snap["data"]) if snap["data"] else
              "none: no problem data is available; work only with the MILP through `tools` "
              "(variables, objective, sub-MIPs) and ctx", ""]
    lines += ["## Solver state now",
              f"elapsed {snap['t']:.0f}s of {snap['time_limit']:.0f}s; primal bound {snap['primal']}; "
              f"dual bound {snap['dual']:.6g}; gap {snap['gap']:.4%}; nodes {snap['nodes']}; "
              f"seconds since last primal improvement {snap['since_improve']:.0f}",
              f"root LP objective {snap['root_lp_obj']}; fractional integer vars at root: "
              f"{snap['root_frac']} of {snap['n_int']}",
              "recent primal improvements (t, obj, source): " +
              json.dumps(snap["improvements"][-8:]), ""]
    lines += ["## Your previous interventions in this run (oldest first)"]
    if not snap["history"]:
        lines.append("none yet")
    for h in snap["history"][-8:]:
        lines.append(json.dumps({k: h[k] for k in ("t", "label", "status", "obj", "improved_incumbent",
                                                   "runtime", "error") if k in h}))
    return "\n".join(lines)


class Idle:
    name = "idle"

    def decide(self, snap):
        return None


class WorkerLNS:
    name = "worker_lns"

    def decide(self, snap):
        if snap["incumbent"] is None:
            return {"kind": "menu", "name": "rens", "params": {}}
        return {"kind": "menu", "name": "random_lns", "params": {"fix_frac": 0.8}}


class RuleSelect:
    """Hand-written selection rule (the 'rubric without LLM' control)."""
    name = "rule_select"

    def decide(self, snap):
        if snap["incumbent"] is None:
            return {"kind": "menu", "name": "rens", "params": {}}
        last = snap["history"][-1] if snap["history"] else None
        if last and last.get("improved_incumbent") and last.get("kind") == "menu":
            return {"kind": "menu", "name": last["name"], "params": last.get("params", {})}
        order = ["rins", "local_branching", "random_lns"]
        tried = [h.get("name") for h in snap["history"]]
        nxt = order[len(tried) % len(order)]
        params = {"local_branching": {"k": 20}, "random_lns": {"fix_frac": 0.8}}.get(nxt, {})
        if snap["since_improve"] > 120:  # stagnation: widen neighbourhoods
            params = {"local_branching": {"k": 50}, "random_lns": {"fix_frac": 0.6}}.get(nxt, {})
        return {"kind": "menu", "name": nxt, "params": params}


class LLMSelect:
    name = "llm_select"

    def __init__(self, llm, include_nl=True):
        self.llm, self.include_nl = llm, include_nl

    def decide(self, snap):
        user = (context_text(snap, self.include_nl) +
                "\n\n## Available heuristics (you must pick one)\n" + menu_text() +
                "\n\nReply with only a JSON object: "
                '{"heuristic": <name>, "params": {...}, "reason": <one sentence>}')
        text = self.llm(SYSTEM, user)
        m = re.search(r"\{.*\}", text, re.S)
        choice = json.loads(m.group(0)) if m else {}
        name = choice.get("heuristic")
        if name not in MENU:
            name = "random_lns" if snap["incumbent"] else "rens"
        params = {k: v for k, v in (choice.get("params") or {}).items() if k in MENU[name]["params"]}
        return {"kind": "menu", "name": name, "params": params, "reason": choice.get("reason")}


class LLMGenerate:
    name = "llm_generate"

    def __init__(self, llm, include_nl=True, tools_doc=None):
        self.llm, self.include_nl = llm, include_nl
        self.tools_doc = tools_doc or TOOLS_DOC
        if not include_nl:
            self.name = "llm_generate_nonl"

    def decide(self, snap):
        prev = [h for h in snap["history"] if h.get("kind") == "code"][-2:]
        prev_txt = ""
        for h in prev:
            prev_txt += (f"\n### Code you wrote at t={h['t']:.0f}s -> status {h['status']}, obj "
                         f"{h.get('obj')}, improved incumbent: {h.get('improved_incumbent')}, "
                         f"error: {h.get('error')}\n```python\n{h['code']}\n```\n")
        user = (context_text(snap, self.include_nl) + prev_txt +
                "\n\n## Task\nWrite a NEW primal heuristic for THIS instance and THIS moment of the "
                "search. Use the problem structure and the solver state; if earlier code failed or "
                "stalled, change approach rather than repeat it. It must return within "
                f"ctx['time_limit'] (= {snap['heur_time']:.0f}s).\n\n" + self.tools_doc +
                "\n\nReply with exactly one ```python code block defining heuristic(data, ctx, tools), "
                "preceded by one sentence explaining the idea.")
        text = self.llm(SYSTEM, user)
        m = re.search(r"```python\n(.*?)```", text, re.S)
        if not m:
            return {"kind": "code", "code": "def heuristic(data, ctx, tools):\n    return None\n",
                    "reason": "no code block in reply"}
        reason = text[: m.start()].strip()[-300:]
        return {"kind": "code", "code": m.group(1), "reason": reason}


class LLMAdapt:
    """Middle ground between select (A2) and generate (A4), mirroring HeuriGuide's 'strategy
    adapter': the LLM must pick one menu heuristic as its base and return a modified version of
    that code, keeping the base's neighbourhood idea. Same context as A2/A4."""
    name = "llm_adapt"

    def __init__(self, llm, include_nl=True):
        self.llm, self.include_nl = llm, include_nl

    def decide(self, snap):
        prev = [h for h in snap["history"] if h.get("kind") == "code"][-2:]
        prev_txt = ""
        for h in prev:
            prev_txt += (f"\n### Code you adapted at t={h['t']:.0f}s (base {h.get('base')}) -> status "
                         f"{h['status']}, obj {h.get('obj')}, improved incumbent: "
                         f"{h.get('improved_incumbent')}, error: {h.get('error')}\n```python\n{h['code']}\n```\n")
        menu_code = "\n".join(f"### {n}\n{m['desc']} Default params: {m['params']}\n```python{m['code']}```"
                              for n, m in MENU.items())
        user = (context_text(snap, self.include_nl) + prev_txt +
                "\n\n## Menu heuristics (full source)\n" + menu_code +
                "\n\n## Task\nPick ONE menu heuristic as your base and ADAPT its code to THIS instance "
                "and THIS moment of the search. Keep the base's core neighbourhood idea (what it fixes or "
                "restricts and then solves as a sub-MIP); you may change which variables are fixed or "
                "freed, set concrete parameter values, add problem-specific selection logic, or chain a "
                "few sub-MIPs of the same kind. Do not replace it with an unrelated algorithm. It must "
                f"return within ctx['time_limit'] (= {snap['heur_time']:.0f}s); ctx['params'] is {{}}.\n\n"
                + TOOLS_DOC +
                "\n\nReply with a first line `BASE: <menu name>`, then one sentence explaining the "
                "adaptation, then exactly one ```python code block defining heuristic(data, ctx, tools).")
        text = self.llm(SYSTEM, user)
        b = re.search(r"BASE:\s*`?([a-z_]+)", text)
        base = b.group(1) if b and b.group(1) in MENU else None
        m = re.search(r"```python\n(.*?)```", text, re.S)
        if not m:
            return {"kind": "code", "base": base, "reason": "no code block in reply",
                    "code": "def heuristic(data, ctx, tools):\n    return None\n"}
        reason = text[: m.start()].strip()[-300:]
        return {"kind": "code", "code": m.group(1), "base": base, "reason": reason}


def make_policy(arm, llm=None):
    return {
        "A0": lambda: Idle(),
        "A0w": lambda: WorkerLNS(),
        "A7": lambda: RuleSelect(),
        "A2": lambda: LLMSelect(llm),
        "A4": lambda: LLMGenerate(llm),
        "A5": lambda: LLMGenerate(llm, include_nl=False),
        "A6": lambda: LLMGenerate(llm, include_nl=False),
        "A6b": lambda: LLMGenerate(llm, include_nl=False),
        "A5L": lambda: LLMGenerate(llm, include_nl=False),
        "A5N": lambda: LLMGenerate(llm, include_nl=False, tools_doc=TOOLS_DOC_NOSUB),
        "A8": lambda: LLMAdapt(llm),
    }[arm]()
