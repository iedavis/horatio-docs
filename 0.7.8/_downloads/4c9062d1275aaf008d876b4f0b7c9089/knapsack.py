# title: Knapsack
# summary: Choose the most valuable set of items that fits: the smallest useful integer program.
# type: MILP
# shows: binary variables, reading an integer answer, the gap and the bound

# %%
import numpy as np

import horatio as hz

rng = np.random.default_rng(3)
n = 40
weight = rng.integers(10, 60, n)
value = weight + rng.integers(1, 25, n)
capacity = int(weight.sum() * 0.4)

# %% [markdown]
# One binary variable per item: 1 to take it. `vtype="B"` makes a variable binary (`"I"` is a general integer).

# %%
m = hz.Model("knapsack")
take = m.add_vars(n, vtype="B", name="take")
m.add_constraint(weight @ take <= capacity, name="capacity")
m.maximize(value @ take)

r = m.solve()
chosen = np.flatnonzero(r.value(take) > 0.5)
print(r.status)
print("value     ", r.objective)
print("weight    ", weight[chosen].sum(), "of", capacity)
print("items     ", chosen.tolist())

# %% [markdown]
# A mixed-integer result also carries a **bound** (no solution can be better than this) and the **gap** between the
# bound and the solution found. The solve stops when the gap is below `mip_gap`, 0.01% by default. Ask for a proof to
# the last unit with `mip_gap=0`.

# %%
r = m.solve(mip_gap=0)
print("value", r.objective, " bound", r.bound, " gap", r.gap, " nodes", r.nodes)
