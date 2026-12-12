# title: The diet problem
# summary: The cheapest day's food that meets nutritional limits, then the same model with one rule added.
# type: LP
# shows: a model built from tables of data, ranges, adding a constraint and re-solving

# %% [markdown]
# Choose servings of each food so that every nutrient lands in its range at the lowest cost.

# %%
import numpy as np

import horatio as hz

foods = ["oats", "milk", "eggs", "bread", "chicken", "beans", "apple"]
price = np.array([0.30, 0.45, 0.50, 0.25, 1.80, 0.60, 0.40])

nutrients = ["calories", "protein (g)", "fat (g)", "fibre (g)"]
low = np.array([1800, 80, 40, 25])
high = np.array([2400, np.inf, 80, np.inf])

#             oats  milk  eggs  bread chicken beans  apple
per_serving = np.array([
    [150, 120, 70, 80, 190, 120, 95],       # calories
    [5, 8, 6, 3, 35, 7, 0.5],               # protein
    [3, 5, 5, 1, 4, 0.5, 0.3],              # fat
    [4, 0, 0, 2, 0, 6, 4],                  # fibre
])

# %% [markdown]
# One block of constraints covers all the nutrients. `lo=` and `hi=` give each row its range.

# %%
m = hz.Model("diet")
buy = m.add_vars(len(foods), lb=0, ub=6, name="buy")
m.add_constraint(per_serving @ buy, lo=low, hi=high, name="nutrition")
m.minimize(price @ buy)


def show(r):
    print(r.status, " cost per day:", round(r.objective, 2))
    for food, servings in zip(foods, r.value(buy)):
        if servings > 1e-6:
            print(f"  {food:8s}{servings:5.2f}")
    for name, amount in zip(nutrients, per_serving @ r.value(buy)):
        print(f"  {name:12s}{amount:7.1f}")


show(m.solve())

# %% [markdown]
# ## Add a rule
# Allow at most two servings of milk and eggs together. The model is changed and solved again.

# %%
m.add_constraint(buy[1] + buy[2] <= 2, name="dairy")
show(m.solve())
