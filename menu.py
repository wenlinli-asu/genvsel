"""The fixed menu for the SELECT arms: classic, problem-agnostic large-neighbourhood
heuristics, written in exactly the same format the GENERATE arm must use, so the two arms
differ only in whether the policy picks one of these or writes new code."""

MENU = {}

MENU["rens"] = dict(
    desc="RENS: fix every integer variable whose root-LP value is integral, solve the sub-MIP. "
         "Good early, when no or poor incumbent exists. No params.",
    params={},
    code='''
def heuristic(data, ctx, tools):
    lp = ctx["root_lp"]
    fix = {k: round(lp[k]) for k in tools.int_vars if abs(lp[k] - round(lp[k])) < 1e-6}
    st, obj, sol = tools.submip(fix=fix, cutoff=ctx.get("incumbent_obj"))
    return sol
''')

MENU["rins"] = dict(
    desc="RINS: fix integer variables on which the incumbent and the root LP agree, solve the "
         "sub-MIP with an objective cutoff. Needs an incumbent. No params.",
    params={},
    code='''
def heuristic(data, ctx, tools):
    inc, lp = ctx["incumbent"], ctx["root_lp"]
    if not inc:
        return None
    fix = {k: inc[k] for k in tools.int_vars if abs(inc[k] - lp[k]) < 1e-6}
    st, obj, sol = tools.submip(fix=fix, cutoff=ctx["incumbent_obj"])
    return sol
''')

MENU["local_branching"] = dict(
    desc="Local branching: search solutions within Hamming distance k of the incumbent "
         "(binary variables), with objective cutoff. Param k (int, typical 10-50).",
    params={"k": 20},
    code='''
def heuristic(data, ctx, tools):
    inc = ctx["incumbent"]
    if not inc:
        return None
    k = int(ctx["params"].get("k", 20))
    coefs, rhs = {}, k
    for v in tools.int_vars:
        if inc[v] > 0.5:
            coefs[v] = -1.0
            rhs -= 1
        else:
            coefs[v] = 1.0
    st, obj, sol = tools.submip(extra_constraints=[(coefs, "<=", rhs)], cutoff=ctx["incumbent_obj"])
    return sol
''')

MENU["random_lns"] = dict(
    desc="Random LNS: fix a random fraction of integer variables to their incumbent values and "
         "re-optimise the rest, repeated while time remains. Param fix_frac (0.5-0.95).",
    params={"fix_frac": 0.8},
    code='''
def heuristic(data, ctx, tools):
    inc = ctx["incumbent"]
    if not inc:
        return None
    frac = float(ctx["params"].get("fix_frac", 0.8))
    best_obj, best = ctx["incumbent_obj"], None
    cur = dict(inc)
    while tools.time_left() > 2:
        names = list(tools.int_vars)
        tools.rng.shuffle(names)
        fix = {k: cur[k] for k in names[: int(frac * len(names))]}
        st, obj, sol = tools.submip(fix=fix, cutoff=best_obj, time_limit=min(10, tools.time_left()))
        if sol is not None and obj < best_obj - 1e-9:
            best_obj, best = obj, sol
            cur = {k: round(sol[k]) for k in tools.int_vars}
    return best
''')


def menu_text():
    lines = []
    for name, m in MENU.items():
        lines.append(f"- {name}: {m['desc']} Default params: {m['params']}")
    return "\n".join(lines)
