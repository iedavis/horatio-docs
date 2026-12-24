# title: A nonconvex model with integers from Pyomo
# summary: Place circles in a square: a local search over the integers, and what its answer means.
# type: Nonconvex, mixed-integer
# shows: the search over integers, node_limit, start values

# %% [markdown]
# Place as many unit circles as is worth while in a 5 by 5 square; each earns its area less a cost. Keeping circles
# apart is a nonconvex constraint, and which circles are used is a choice of binaries. Horatio searches over the
# binaries by branch-and-bound, solving each node to a local optimum and setting nodes aside heuristically, so its
# answer is the best integer-feasible point it found, with no bound.

# %%
import math

import pyomo.environ as pe

n, r, s, cost = 6, 1.0, 5.0, 1.5
big = 2 * s * s  # the separation is needed only between used circles


def build(centres):
    m = pe.ConcreteModel()
    m.I = pe.RangeSet(0, n - 1)
    m.u = pe.Var(m.I, within=pe.Binary, initialize=1)
    m.k = pe.Var(within=pe.Integers, bounds=(0, n))
    m.x = pe.Var(m.I, bounds=(r, s - r), initialize={i: c[0] for i, c in enumerate(centres)})
    m.y = pe.Var(m.I, bounds=(r, s - r), initialize={i: c[1] for i, c in enumerate(centres)})
    m.count = pe.Constraint(expr=sum(m.u[i] for i in m.I) == m.k)
    m.order = pe.Constraint(range(n - 1), rule=lambda m, i: m.u[i] >= m.u[i + 1])
    m.apart = pe.Constraint(
        [(i, j) for i in range(n) for j in range(i + 1, n)],
        rule=lambda m, i, j: (m.x[i] - m.x[j]) ** 2 + (m.y[i] - m.y[j]) ** 2
        >= (2 * r) ** 2 - big * (2 - m.u[i] - m.u[j]),
    )
    m.value = pe.Objective(expr=(math.pi * r * r - cost) * m.k, sense=pe.maximize)
    return m


# %% [markdown]
# From a start with the circles in a grid, the search settles on 4 circles. Five fit (the four corners and the
# centre), and from a start near that layout the search finds them: start values are where each node's local solve
# begins. `node_limit` caps the search.

# %%
lo, hi, mid = r, s - r, s / 2
starts = {
    "grid": [(lo + (hi - lo) * (i % 3) / 2, lo + (hi - lo) * (i // 3)) for i in range(n)],
    "corners and centre": [(lo, lo), (hi, lo), (lo, hi), (hi, hi), (mid, mid), (mid, lo)],
}
opt = pe.SolverFactory("horatio")
opt.options["node_limit"] = 500
for label, centres in starts.items():
    m = build(centres)
    res = opt.solve(m)
    print(f"{label} start: {round(pe.value(m.k))} circles, value {pe.value(m.value):.6f}")
print("message:", str(res.solver.message).replace("\\x3a", ":").split("; objective")[0])
