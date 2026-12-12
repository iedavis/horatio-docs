# title: Starting from a known answer
# summary: Give an integer search a solution to start from, such as yesterday's plan.
# type: MILP
# shows: set_start, start_used, start= for one solve, as_start

# %%
import numpy as np

import horatio as hz

rng = np.random.default_rng(15)
n, rows = 50, 6
A = rng.integers(1, 100, (rows, n)).astype(float)
value = A.sum(axis=0) / rows + rng.integers(0, 20, n)       # items that are hard to tell apart

m = hz.Model("warm")
take = m.add_vars(n, vtype="B", name="take")
limit = m.add_constraint(A @ take <= A.sum(axis=1) * 0.3)
m.maximize(value @ take)

first = m.solve(mip_gap=1e-3, time_limit=30)
print("first solve ", first.status, round(first.objective, 1), " nodes", first.nodes)

# %% [markdown]
# The data change a little. The old plan, trimmed if need be, is a good place to start.

# %%
value2 = value + rng.integers(-2, 3, n)
m.maximize(value2 @ take)

cold = m.solve(mip_gap=1e-3, time_limit=30)
warm = m.solve(mip_gap=1e-3, time_limit=30, start=first.as_start())
print("from nothing", round(cold.objective, 1), " nodes", cold.nodes, " work", round(cold.work, 3))
print("from a start", round(warm.objective, 1), " nodes", warm.nodes, " work", round(warm.work, 3))
print("start used  ", warm.start_used)

# %% [markdown]
# A start never changes what the right answer is, only how the search reaches it, and it does not always save work.
# It matters most when the search would take long to find a good solution by itself.
#
# `set_start` keeps a start on the model for every later solve. Entries can be given for some variables only:

# %%
m.set_start(take[:10], first.value(take)[:10])
r = m.solve(mip_gap=1e-3, time_limit=30)
print(r.status, round(r.objective, 1))
