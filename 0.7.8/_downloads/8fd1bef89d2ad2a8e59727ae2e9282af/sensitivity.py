# title: Duals and sensitivity
# summary: What is one more unit of a resource worth? Check the answer by trying it.
# type: LP
# shows: dual, slack, reduced_cost

# %%
import numpy as np

import horatio as hz

product = ["bench", "table", "stool", "desk"]
resource = ["timber", "labour", "finishing"]
use = np.array([[4, 6, 2, 9], [2, 4, 1, 3], [1, 2, 1, 2]], dtype=float)
have = np.array([290, 240, 140], dtype=float)
profit = np.array([15, 22, 27, 63], dtype=float)

m = hz.Model("furniture")
make = m.add_vars(4, lb=0, name="make")
res = m.add_constraint(use @ make <= have, name="resources")
m.maximize(profit @ make)
r = m.solve()

print("profit", round(r.objective, 2))
for name, amount, cost in zip(product, r.value(make), r.reduced_cost(make)):
    print(f"  {name:8s} make {amount:6.2f}   reduced cost {cost:7.2f}")
for name, dual, slack in zip(resource, r.dual(res), r.slack(res)):
    print(f"  {name:10s} left over {slack:6.2f}   worth {dual:6.2f} per unit")

# %% [markdown]
# * A resource with some left over is worth nothing at the margin: its dual is zero.
# * A product that is not made has a negative reduced cost: what forcing one in would lose.
#
# ## Check it
# Add one unit of each resource in turn and compare.

# %%
base = r.objective
for k, name in enumerate(resource):
    more = have.copy()
    more[k] += 1
    m.set_constraint_bounds(res, hi=more)
    print(f"one more {name:10s} gains {m.solve().objective - base:6.2f}   dual said {r.dual(res)[k]:6.2f}")
