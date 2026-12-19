# title: Finding out why a model has no solution
# summary: Use the certificate of infeasibility, then relax the rules to see how far they are apart.
# type: LP
# shows: status, farkas_dual, elastic variables

# %%
import numpy as np

import horatio as hz

# %% [markdown]
# Two plants supply three customers, and there is not enough to go round.

# %%
supply = np.array([60.0, 50.0])
demand = np.array([40.0, 45.0, 35.0])

m = hz.Model("short")
x = m.add_vars(6, lb=0, name="x")                       # plant p to customer c, row by row
from_plant = m.add_constraint(np.kron(np.eye(2), np.ones(3)) @ x <= supply, name="supply")
to_customer = m.add_constraint(np.kron(np.ones(2), np.eye(3)) @ x >= demand, name="demand")
m.minimize(x.sum())

r = m.solve()
print(r.status)

# %% [markdown]
# For a continuous problem the result holds a **certificate**: multipliers on the constraints that prove no point
# satisfies them all. The constraints with non-zero multipliers are the ones in conflict.

# %%
print("supply rows", r.farkas_dual(from_plant).round(4))
print("demand rows", r.farkas_dual(to_customer).round(4))
print("total supply", supply.sum(), " total demand", demand.sum())

# %% [markdown]
# ## Relax and measure
# Allow each customer to go short, and minimise the total shortage.

# %%
short = m.add_vars(3, lb=0, name="short")
m.replace_constraint(to_customer, np.kron(np.ones(2), np.eye(3)) @ x + short >= demand)
m.minimize(short.sum())
r = m.solve()
print(r.status, " total shortage", round(r.objective, 4))
print("per customer", r.value(short).round(4))
