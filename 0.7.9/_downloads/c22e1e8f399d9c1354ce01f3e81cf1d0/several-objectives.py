# title: Cost first, then overtime
# summary: Plan a week's staffing at least cost, then cut overtime without giving up more than 2% of that cost.
# type: MILP
# shows: set_objective_n, priorities, weights, rel_tol, r.objectives

# %% [markdown]
# A team covers six shifts. Regular hours cost 30 an hour, overtime 45, and an agency worker 60. The first aim is
# the least cost; among plans that cost that much, the second is as little overtime as possible.
#
# Each objective gets an index and a **priority**; the higher priority is solved first, and later ones are solved
# with it held at the value found. Index 0 is the model's own objective, set by `minimize`.

# %%
import numpy as np

import horatio as hz

need = np.array([38.0, 42.0, 30.0, 45.0, 40.0, 25.0])        # hours needed in each shift
regular_cap = 36.0                                          # regular hours each shift
staff = 9                                                   # people who can work overtime

m = hz.Model("staffing")
regular = m.add_vars(6, lb=0, ub=regular_cap, name="regular")
overtime = m.add_vars(6, lb=0, ub=staff * 2.0, name="overtime")
agency = m.add_vars(6, lb=0, ub=16, vtype="I", name="agency")      # whole hours
m.add_constraint(regular + overtime + agency >= need, name="cover")
m.add_constraint(overtime.sum() <= 40, name="overtime_week")

cost = 30 * regular.sum() + 45 * overtime.sum() + 60 * agency.sum()
m.minimize(cost)
m.set_objective_n(None, 0, priority=2)                     # cost: solved first
m.set_objective_n(overtime.sum(), 1, priority=1)           # then overtime hours

r = m.solve()
print(r.status.name, " objectives", [round(v, 4) for v in r.objectives])
print("overtime", r.value(overtime).round(1).tolist())
print("agency  ", r.value(agency).round(1).tolist())

# %% [markdown]
# At the least cost, every hour above the regular ones is overtime, the cheaper kind: there is no plan as cheap
# with less, so the second stage keeps it.
#
# ## Giving a little on the first aim
# `rel_tol` lets the later stages move the cost up to 2% above its least value. Here that buys less overtime.

# %%
m.set_objective_n(None, 0, priority=2, rel_tol=0.02)
r = m.solve()
print(r.status.name, " objectives", [round(v, 4) for v in r.objectives])
print("overtime", r.value(overtime).round(1).tolist())
print("agency  ", r.value(agency).round(1).tolist())

# %% [markdown]
# ## One priority, weighted
# Objectives of the same priority are added with their weights: here each overtime hour counts 20 on top of its
# cost, which makes it dearer than an agency hour.

# %%
m.set_objective_n(None, 0, priority=1, weight=1.0)
m.set_objective_n(overtime.sum(), 1, priority=1, weight=20.0)
r = m.solve()
print(r.status.name, " objectives", [round(v, 4) for v in r.objectives])
print("overtime", r.value(overtime).round(1).tolist())
print("agency  ", r.value(agency).round(1).tolist())
