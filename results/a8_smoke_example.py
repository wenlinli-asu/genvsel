def heuristic(data, ctx, tools):
    inc, lp = ctx["incumbent"], ctx["root_lp"]
    if not inc or not lp:
        return None
    nC, nF = len(data["demand"]), len(data["capacity"])
    tc = data["transport_cost"]
    ivs = set(tools.int_vars)
    def yn(j): return f"y_{j}"
    def xn(i, j): return f"x_{i}_{j}"
    if yn(0) not in ivs or xn(0, 0) not in ivs:
        # unknown naming: plain RINS
        fix = {k: inc[k] for k in tools.int_vars if abs(inc[k] - lp.get(k, inc[k])) < 1e-6}
        st, obj, sol = tools.submip(fix=fix, cutoff=ctx["incumbent_obj"],
                                    time_limit=max(1, tools.time_left() - 2))
        return sol
    cand = [j for j in range(nF) if lp.get(yn(j), 0) > 1e-6 or inc.get(yn(j), 0) > 0.5]
    cset = set(cand)
    fix = {}
    for j in range(nF):
        if j not in cset:
            fix[yn(j)] = 0
    K = 12
    for i in range(nC):
        allowed = set()
        for j in range(nF):
            if inc.get(xn(i, j), 0) > 0.5 or lp.get(xn(i, j), 0) > 1e-6:
                allowed.add(j)
        row = tc[i]
        near = sorted(cand, key=lambda j: row[j])[:K]
        allowed.update(near)
        for j in range(nF):
            if j not in allowed:
                fix[xn(i, j)] = 0
    best_obj, best = ctx["incumbent_obj"], None
    tl = max(1, min(14, tools.time_left() - 3))
    st, obj, sol = tools.submip(fix=fix, cutoff=best_obj, time_limit=tl)
    if sol is not None and obj is not None and obj < best_obj - 1e-9:
        best_obj, best = obj, sol
    if best is None and tools.time_left() > 4:
        fix2 = {k: inc[k] for k in tools.int_vars if abs(inc[k] - lp.get(k, inc[k])) < 1e-6}
        st, obj, sol = tools.submip(fix=fix2, cutoff=best_obj,
                                    time_limit=max(1, tools.time_left() - 2))
        if sol is not None and obj is not None and obj < best_obj - 1e-9:
            best = sol
    return best
