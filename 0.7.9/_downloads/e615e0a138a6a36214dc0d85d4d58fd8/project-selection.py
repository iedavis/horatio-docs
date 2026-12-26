# title: Project selection rules
# summary: Choose projects within a budget, with a bonus for a pair done together and a set-up cost per region.
# type: MILP
# shows: add_and, add_or, logical rules on binaries

# %% [markdown]
# Eight projects, each with a cost and a value, compete for a budget of 100. Two rules make it more than a knapsack:
#
# - projects 0 and 1 share a test site: doing **both** saves 15 (`both = 1` exactly when 0 **and** 1 are chosen);
# - projects lie in three regions, and working in a region at all costs 12 to set up (`active[k] = 1` exactly when
#   **any** project of region `k` is chosen).
#
# `add_and` and `add_or` write such rules as rows on the binaries alone.

# %%
import numpy as np

import horatio as hz

cost = np.array([30.0, 25.0, 20.0, 35.0, 15.0, 40.0, 10.0, 22.0])
value = np.array([42.0, 33.0, 27.0, 50.0, 19.0, 45.0, 24.0, 30.0])
region = np.array([0, 0, 1, 1, 1, 2, 2, 2])

m = hz.Model("projects")
pick = m.add_vars(8, vtype="B", name="pick")
both = m.add_var(vtype="B", name="both_0_1")
active = m.add_vars(3, vtype="B", name="active")

m.add_and(both, [pick[0], pick[1]], name="shared_site")
for k in range(3):
    m.add_or(active[k], [pick[i] for i in np.flatnonzero(region == k)], name=f"region_{k}")
m.add_constraint(cost @ pick - 15 * both <= 100, name="budget")
m.maximize(value @ pick - 12 * active.sum())

r = m.solve()
print(r.status.name, " value", r.objective)
print("chosen  ", np.flatnonzero(r.value(pick) > 0.5).tolist())
print("both 0,1", round(r.value(both)), " regions", r.value(active).round().astype(int).tolist())
print("spent   ", cost @ r.value(pick) - 15 * r.value(both))

# %% [markdown]
# "Not" is `1 - z`. Say project 6 builds on project 5, so 6 without 5 is ruled out: the AND of "6" and "not 5"
# must be 0. A helper binary holds "not 5".

# %%
not5 = m.add_var(vtype="B", name="not_5")
m.add_constraint(not5 == 1 - pick[5])
clash = m.add_var(vtype="B", name="clash")
m.add_and(clash, [pick[6], not5])
m.add_constraint(clash == 0)

r = m.solve()
print(r.status.name, " value", r.objective, " chosen", np.flatnonzero(r.value(pick) > 0.5).tolist())
