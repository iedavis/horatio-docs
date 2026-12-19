# title: Workforce scheduling, step by step
# summary: Fill a week's shifts at least cost, then add fairness rules one at a time.
# type: MILP
# shows: building a model in stages, adding constraints and variables, seeing the price of each rule

# %% [markdown]
# Seven days, one shift a day. Each shift needs a given number of people; each person has a daily rate and some days
# they cannot work.

# %%
import numpy as np

import horatio as hz

days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
need = np.array([4, 4, 5, 5, 6, 7, 5])
names = ["Ada", "Ben", "Cal", "Dee", "Eve", "Fay", "Gus", "Hal", "Ivy"]
rate = np.array([100, 110, 95, 130, 105, 120, 90, 125, 115])
rng = np.random.default_rng(4)
free = (rng.uniform(size=(len(names), len(days))) < 0.85).astype(float)     # 1 where the person can work

# %% [markdown]
# ## Step 1: cover the shifts
# `work[p, d]` is 1 when person `p` works day `d`. An upper bound of 0 rules out the days they cannot.

# %%
P, D = len(names), len(days)
m = hz.Model("rota")
work = m.add_vars(P * D, lb=0, ub=free.ravel(), vtype="B", name="work")
per_day = np.kron(np.ones((1, P)), np.eye(D))          # rows: days
per_person = np.kron(np.eye(P), np.ones((1, D)))       # rows: people
m.add_constraint(per_day @ work == need, name="cover")
wages = np.repeat(rate, D) @ work
m.minimize(wages)


def show(r):
    rota = r.value(work).reshape(P, D) > 0.5
    print(r.status, f" wages {np.repeat(rate, D) @ r.value(work):,.0f}")
    print("      " + " ".join(days), " days")
    for name, row in zip(names, rota):
        print(f"{name:5s} " + " ".join(" x " if on else " . " for on in row), f" {row.sum()}")


show(m.solve())

# %% [markdown]
# ## Step 2: nobody works more than five days

# %%
m.add_constraint(per_person @ work <= 5, name="five_days")
show(m.solve())

# %% [markdown]
# ## Step 3: share the work evenly
# Add two variables, the most and the fewest days anyone works, and charge for the difference between them.

# %%
most = m.add_var(lb=0, name="most")
fewest = m.add_var(lb=0, name="fewest")
m.add_constraint(per_person @ work - most <= 0, name="at_most")
m.add_constraint(per_person @ work - fewest >= 0, name="at_least")
m.minimize(wages + 50 * (most - fewest))

show(m.solve())
