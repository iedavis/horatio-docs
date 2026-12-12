# title: Column generation: cutting stock
# summary: Cut rolls into ordered widths with as few rolls as possible, creating cutting patterns as they are needed.
# type: LP and MILP
# shows: Column, add_var with a column, duals as prices, a small integer model for pricing

# %% [markdown]
# Rolls are 100 wide. Customers want pieces of several widths. A **pattern** says how many pieces of each width to
# cut from one roll; there are far too many patterns to list. Column generation starts with a few, and uses the duals
# to find a new pattern worth adding.

# %%
import numpy as np

import horatio as hz

roll = 100
width = np.array([45, 36, 31, 14, 23])
ordered = np.array([97, 610, 395, 211, 180])

# start with one simple pattern per width
patterns = [np.eye(len(width))[i] * (roll // width[i]) for i in range(len(width))]

master = hz.Model("cutting")
use = master.add_vars(len(patterns), lb=0, name="use")
demand = master.add_constraint(np.array(patterns).T @ use >= ordered, name="demand")
master.minimize(use.sum())

# %% [markdown]
# The **pricing** problem asks for the pattern whose pieces are worth most at the current duals. If it is worth more
# than the one roll it costs, adding it lowers the total.

# %%
def best_pattern(price):
    p = hz.Model("pricing")
    cut = p.add_vars(len(width), lb=0, vtype="I", name="cut")
    p.add_constraint(width @ cut <= roll)
    p.maximize(price @ cut)
    r = p.solve(mip_gap=0)
    return r.value(cut).round(), r.objective


while True:
    r = master.solve()
    pattern, worth = best_pattern(r.dual(demand))
    if worth <= 1 + 1e-6:
        break
    master.add_var(lb=0, obj=1, column=hz.Column([(demand, pattern)]))
    patterns.append(pattern)
    print(f"rolls {r.objective:8.2f}   new pattern {pattern.astype(int).tolist()}  worth {worth:.3f}")
print(f"best possible with whole or part rolls: {r.objective:.2f}")

# %% [markdown]
# ## Whole rolls
# Solve once more in integers over the patterns found. The linear bound shows how close this is to the best possible.

# %%
final = hz.Model("cutting-integer")
rolls = final.add_vars(len(patterns), lb=0, vtype="I", name="rolls")
final.add_constraint(np.array(patterns).T @ rolls >= ordered)
final.minimize(rolls.sum())
whole = final.solve()
print("rolls to cut", int(round(whole.objective)), " lower bound", int(np.ceil(r.objective - 1e-6)))
for pattern, count in zip(patterns, whole.value(rolls).round().astype(int)):
    if count:
        print(f"{count:5d} × {pattern.astype(int).tolist()}")
