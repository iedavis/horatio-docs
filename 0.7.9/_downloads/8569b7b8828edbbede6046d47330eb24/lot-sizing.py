# title: Production planning and lot sizing
# summary: Decide when to set up a machine and how much to make, against demand that varies by week.
# type: MILP
# shows: stock carried between periods, setup binaries, comparing with a simple policy

# %% [markdown]
# Each week's demand must be met from that week's production or from stock. Running the machine at all in a week
# costs a setup; holding stock costs money too. So production comes in batches.

# %%
import numpy as np

import horatio as hz

demand = np.array([60, 40, 90, 120, 30, 0, 80, 100, 50, 130, 70, 90], dtype=float)
T = len(demand)
setup_cost, hold_cost, unit_cost, capacity = 400.0, 2.0, 5.0, 220.0

m = hz.Model("lots")
make = m.add_vars(T, lb=0, name="make")
stock = m.add_vars(T, lb=0, name="stock")
run = m.add_vars(T, vtype="B", name="run")

# stock at the end of a week = last week's stock + made - demand
previous = np.eye(T, k=-1)
m.add_constraint(stock - previous @ stock - make == -demand, name="balance")
m.add_constraint(make - capacity * run <= 0, name="only_when_running")
m.minimize(setup_cost * run.sum() + hold_cost * stock.sum() + unit_cost * make.sum())

r = m.solve()
print(r.status, f" cost {r.objective:,.0f}", " nodes", r.nodes)
made, held = r.value(make).round() + 0.0, r.value(stock).round() + 0.0
print("week  demand  make  stock")
for t in range(T):
    print(f"{t + 1:4d}{demand[t]:8.0f}{made[t]:6.0f}{held[t]:7.0f}")

# %% [markdown]
# Making each week's demand in that week keeps no stock but pays a setup almost every week:

# %%
print(f"make-to-order cost {setup_cost * (demand > 0).sum() + unit_cost * demand.sum():,.0f}")
