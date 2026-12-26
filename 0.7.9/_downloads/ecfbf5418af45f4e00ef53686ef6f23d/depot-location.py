# title: The best site for a depot
# summary: Place a depot to minimise the total distance travelled to customers.
# type: SOCP
# shows: one second-order cone per customer, the dual of a cone

# %% [markdown]
# Distance is `‖p − x‖`, the length of the vector from the depot `x` to a customer at `p`. Bounding it by a variable,
# `‖p_i − x‖ ≤ t_i`, is a **second-order cone**, and the total to minimise is `sum(weight_i · t_i)`.

# %%
import numpy as np

import horatio as hz

rng = np.random.default_rng(9)
customers = 12
point = rng.uniform(0, 100, (customers, 2)).round(1)
weight = rng.integers(1, 10, customers).astype(float)       # visits per week

m = hz.Model("depot")
x = m.add_vars(2, name="x")
t = m.add_vars(customers, lb=0, name="t")
cones = [m.add_constraint(hz.norm2(point[k] - x) <= t[k]) for k in range(customers)]
m.minimize(weight @ t)

r = m.solve()
site = r.value(x)
print(r.status, " weekly distance", round(r.objective, 2))
print("depot at", site.round(2), " average of the customers", (weight @ point / weight.sum()).round(2))

# %% [markdown]
# The best site is not the weighted average: that minimises the sum of *squared* distances.
#
# ## A second rule
# Now no customer may be more than 60 away.

# %%
m.add_constraint(t <= 60, name="reach")
r = m.solve()
print(r.status, " weekly distance", round(r.objective, 2), " depot at", r.value(x).round(2))
print("furthest customer", round(float(r.value(t).max()), 2))
