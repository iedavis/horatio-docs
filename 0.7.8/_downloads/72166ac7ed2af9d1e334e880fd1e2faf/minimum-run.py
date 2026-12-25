# title: Production lines with a minimum run
# summary: Run each line at zero or at least its minimum batch, written as indicator constraints and as big-M rows.
# type: MILP
# shows: add_indicator, the same model written with big-M rows, finite bounds

# %% [markdown]
# Five production lines can make the same product. A line that runs has a fixed set-up cost and must make at least
# 50 units, up to its capacity; a line that is off makes nothing. The binary `on[i]` says which lines run.
#
# An **indicator constraint** states the rule as it reads: `x >= 50` holds where `on` is 1, and `x <= 0` where it
# is 0. Horatio turns it into big-M rows at each solve, with M taken from the variables' bounds, so each variable
# needs a finite bound on the side that can break the row (here the capacity, `ub`).

# %%
import numpy as np

import horatio as hz

capacity = np.array([120.0, 90.0, 200.0, 150.0, 80.0])
setup = np.array([900.0, 500.0, 1600.0, 1500.0, 350.0])
unit_cost = np.array([4.0, 5.5, 3.0, 3.5, 6.5])
demand = 230.0

m = hz.Model("lines")
x = m.add_vars(5, lb=0, ub=capacity, name="make")
on = m.add_vars(5, vtype="B", name="on")
m.add_indicator(on, 1, x >= 50, name="min_run")      # one indicator per line
m.add_indicator(on, 0, x <= 0, name="off")
m.add_constraint(x.sum() >= demand, name="demand")
m.minimize(setup @ on + unit_cost @ x)

r = m.solve()
print(r.status.name, f" cost {r.objective:,.1f}")
print("on  ", r.value(on).round().astype(int).tolist())
print("make", (r.value(x).round(1) + 0.0).tolist())

# %% [markdown]
# The small line 4 runs at exactly its minimum of 50, and the large line 2 makes only 180 of its 200: running line
# 4 for just the 30 units still needed is not allowed.
#
# ## The same model with big-M rows
# Written by hand, the rule is two rows per line: `x >= 50·on` and `x <= capacity·on`. The answer is the same.
# Indicators save writing the M, and keep it right when a bound changes between solves.

# %%
b = hz.Model("lines, big-M")
x2 = b.add_vars(5, lb=0, ub=capacity, name="make")
on2 = b.add_vars(5, vtype="B", name="on")
b.add_constraint(x2 - 50 * on2 >= 0, name="min_run")
b.add_constraint(x2 - np.diag(capacity) @ on2 <= 0, name="off")
b.add_constraint(x2.sum() >= demand, name="demand")
b.minimize(setup @ on2 + unit_cost @ x2)

r2 = b.solve()
print(r2.status.name, f" cost {r2.objective:,.1f}")
print("make", (r2.value(x2).round(1) + 0.0).tolist())

# %% [markdown]
# A tighter capacity on one line changes the M of its indicator at the next solve, with nothing to rewrite:

# %%
capacity[2] = 100
m.set_bounds(x, ub=capacity)
r = m.solve()
print(r.status.name, f" cost {r.objective:,.1f}")
print("make", (r.value(x).round(1) + 0.0).tolist())
