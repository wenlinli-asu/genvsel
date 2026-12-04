"""Instance generators (Gasse et al. 2019 style) that also emit structured data and a
natural-language description, so LLM arms can see problem semantics.

Each instance is written as three files sharing a stem:
  <stem>.lp    the MILP, readable by SCIP
  <stem>.json  structured data + variable naming scheme (for heuristics)
  <stem>.txt   natural-language description

Usage:
  python gen_instances.py --family setcover --n 10 --rows 1000 --cols 1000 --out instances/sc_medium
  python gen_instances.py --family cfl --n 10 --customers 200 --facilities 100 --out instances/cfl_medium
"""
import argparse
import json
import os

import numpy as np


def write_lp(path, obj_terms, constraints, binaries, continuous_bounds=None):
    """obj_terms: list of (coef, var). constraints: list of (name, [(coef, var)], sense, rhs)."""
    with open(path, "w") as f:
        f.write("Minimize\n obj:")
        for i, (c, v) in enumerate(obj_terms):
            f.write(f" {'+' if c >= 0 else '-'} {abs(c):.10g} {v}")
            if i % 8 == 7:
                f.write("\n")
        f.write("\nSubject To\n")
        for name, terms, sense, rhs in constraints:
            f.write(f" {name}:")
            for i, (c, v) in enumerate(terms):
                f.write(f" {'+' if c >= 0 else '-'} {abs(c):.10g} {v}")
                if i % 8 == 7:
                    f.write("\n")
            f.write(f" {sense} {rhs:.10g}\n")
        f.write("Bounds\n")
        for v, (lb, ub) in (continuous_bounds or {}).items():
            f.write(f" {lb} <= {v} <= {ub}\n")
        f.write("Binary\n")
        for i, v in enumerate(binaries):
            f.write(f" {v}")
            if i % 10 == 9:
                f.write("\n")
        f.write("\nEnd\n")


# --------------------------------------------------------------------------- set cover
def gen_setcover(rng, n_rows, n_cols, density=0.05, max_coef=100):
    """Balas & Ho style generator as used by Gasse et al.: every row and column non-empty."""
    nnzrs = int(n_rows * n_cols * density)
    indices = np.empty((nnzrs,), dtype=int)
    indices[0:n_cols] = np.arange(n_cols)
    indices[n_cols:2 * n_cols] = np.arange(n_cols)
    indices[2 * n_cols:] = rng.choice(n_cols, size=nnzrs - 2 * n_cols, replace=True)
    # rows: each row gets at least one entry
    row_of = np.empty((nnzrs,), dtype=int)
    row_of[:n_rows] = np.arange(n_rows)
    row_of[n_rows:] = rng.choice(n_rows, size=nnzrs - n_rows, replace=True)
    rng.shuffle(row_of)
    pairs = sorted(set(zip(row_of.tolist(), indices.tolist())))
    rows = [[] for _ in range(n_rows)]
    for r, c in pairs:
        rows[r].append(c)
    costs = rng.integers(1, max_coef + 1, size=n_cols)
    return rows, costs


def emit_setcover(stem, rows, costs):
    n_cols = len(costs)
    var = lambda j: f"x_{j}"
    obj = [(int(costs[j]), var(j)) for j in range(n_cols)]
    cons = [(f"cover_{i}", [(1, var(j)) for j in cols], ">=", 1) for i, cols in enumerate(rows)]
    write_lp(stem + ".lp", obj, cons, [var(j) for j in range(n_cols)])
    data = {
        "family": "setcover",
        "n_elements": len(rows),
        "n_sets": n_cols,
        "set_cost": costs.tolist(),
        "element_covered_by": rows,  # element i can be covered by any set in this list
        "var_names": {"x_j": "1 if set j is selected"},
    }
    json.dump(data, open(stem + ".json", "w"))
    sizes = [len(r) for r in rows]
    nl = (
        f"A company must provide {len(rows)} required services (elements). It can buy any of "
        f"{n_cols} service packages (sets). Package j costs set_cost[j] (integers 1-100) and provides "
        f"a subset of the services; each service is offered by between {min(sizes)} and {max(sizes)} "
        f"packages (avg {np.mean(sizes):.1f}). Choose the cheapest collection of packages so that every "
        f"service is provided by at least one chosen package.\n"
        f"Decision variables: binary x_j = 1 if package j is bought (j = 0..{n_cols - 1}).\n"
        f"Data fields: set_cost[j], element_covered_by[i] = list of packages offering service i."
    )
    open(stem + ".txt", "w").write(nl)


# --------------------------------------------------------------------- facility location
def gen_cfl(rng, n_customers, n_facilities, ratio=5.0):
    """Cornuejols et al. (1991) generator as used by Gasse et al."""
    c_x, c_y = rng.random(n_customers), rng.random(n_customers)
    f_x, f_y = rng.random(n_facilities), rng.random(n_facilities)
    demands = rng.integers(5, 36, size=n_customers)
    capacities = rng.integers(10, 161, size=n_facilities)
    fixed = (rng.integers(100, 111, size=n_facilities) * np.sqrt(capacities)
             + rng.integers(0, 91, size=n_facilities)).astype(int)
    capacities = (capacities * ratio * demands.sum() / capacities.sum()).astype(int)
    dist = np.sqrt((c_x[:, None] - f_x[None, :]) ** 2 + (c_y[:, None] - f_y[None, :]) ** 2)
    trans = dist * 10 * demands[:, None]
    return dict(c_x=c_x, c_y=c_y, f_x=f_x, f_y=f_y, demands=demands,
                capacities=capacities, fixed=fixed, trans=trans)


def emit_cfl(stem, d, single_source=False):
    n_c, n_f = len(d["demands"]), len(d["capacities"])
    x = lambda i, j: f"x_{i}_{j}"
    y = lambda j: f"y_{j}"
    obj = [(int(d["fixed"][j]), y(j)) for j in range(n_f)]
    obj += [(float(d["trans"][i, j]), x(i, j)) for i in range(n_c) for j in range(n_f)]
    cons = []
    for i in range(n_c):
        cons.append((f"demand_{i}", [(1, x(i, j)) for j in range(n_f)], "=", 1))
    for j in range(n_f):
        terms = [(int(d["demands"][i]), x(i, j)) for i in range(n_c)] + [(-int(d["capacities"][j]), y(j))]
        cons.append((f"capacity_{j}", terms, "<=", 0))
    cons.append(("total_capacity", [(int(d["capacities"][j]), y(j)) for j in range(n_f)], ">=",
                 int(d["demands"].sum())))
    for i in range(n_c):
        for j in range(n_f):
            cons.append((f"tight_{i}_{j}", [(1, x(i, j)), (-1, y(j))], "<=", 0))
    if single_source:  # each customer served by exactly one facility: x binary, much harder primal side
        write_lp(stem + ".lp", obj, cons, [y(j) for j in range(n_f)] +
                 [x(i, j) for i in range(n_c) for j in range(n_f)])
    else:
        bounds = {x(i, j): (0, 1) for i in range(n_c) for j in range(n_f)}
        write_lp(stem + ".lp", obj, cons, [y(j) for j in range(n_f)], bounds)
    data = {
        "family": "cfl_single_source" if single_source else "cfl",
        "n_customers": n_c,
        "n_facilities": n_f,
        "customer_xy": np.stack([d["c_x"], d["c_y"]], 1).round(5).tolist(),
        "facility_xy": np.stack([d["f_x"], d["f_y"]], 1).round(5).tolist(),
        "demand": d["demands"].tolist(),
        "capacity": d["capacities"].tolist(),
        "fixed_cost": d["fixed"].tolist(),
        "transport_cost": np.round(d["trans"], 6).tolist(),  # [i][j] cost of serving ALL of customer i from j
        "var_names": {"y_j": "binary, 1 if facility j open",
                      "x_i_j": ("binary, 1 if customer i is served by facility j" if single_source else
                                "continuous in [0,1], fraction of customer i's demand served by j")},
    }
    json.dump(data, open(stem + ".json", "w"))
    ss = ("Each customer must be served entirely by exactly ONE open facility (single sourcing): "
          "x_i_j is binary. " if single_source else "")
    nl = (
        f"Capacitated facility location. {ss}There are {n_c} customers and {n_f} candidate facility sites, "
        f"all located in the unit square. Opening facility j costs fixed_cost[j] and gives capacity "
        f"capacity[j]; customer i has demand demand[i]. Serving a fraction x_i_j of customer i from "
        f"facility j costs x_i_j * transport_cost[i][j], where transport_cost is proportional to the "
        f"Euclidean distance times demand. Every customer's demand must be fully served (sum_j x_i_j = 1), "
        f"only from open facilities, and the total demand assigned to a facility may not exceed its "
        f"capacity. Total capacity is about {d['capacities'].sum() / d['demands'].sum():.1f}x total demand. "
        f"Minimize total fixed plus transport cost.\n"
        f"Decision variables: binary y_j (open facility j), "
        f"{'binary' if single_source else 'continuous'} x_i_j{'' if single_source else ' in [0,1]'}.\n"
        f"Data fields: customer_xy, facility_xy, demand, capacity, fixed_cost, transport_cost[i][j]."
    )
    open(stem + ".txt", "w").write(nl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["setcover", "cfl"], required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=1000)
    ap.add_argument("--cols", type=int, default=1000)
    ap.add_argument("--customers", type=int, default=200)
    ap.add_argument("--facilities", type=int, default=100)
    ap.add_argument("--single_source", action="store_true")
    ap.add_argument("--ratio", type=float, default=5.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    for k in range(a.n):
        fam = "cflss" if a.single_source else a.family
        stem = os.path.join(a.out, f"{fam}_{k:03d}")
        if a.family == "setcover":
            emit_setcover(stem, *gen_setcover(rng, a.rows, a.cols))
        else:
            emit_cfl(stem, gen_cfl(rng, a.customers, a.facilities, a.ratio), a.single_source)
        print("wrote", stem)


if __name__ == "__main__":
    main()
