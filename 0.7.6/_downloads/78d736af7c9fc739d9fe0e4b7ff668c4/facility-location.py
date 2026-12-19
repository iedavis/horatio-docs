# title: Facility location
# summary: Decide which warehouses to open and which one serves each customer.
# type: MILP
# shows: a two-index block of variables, on/off links, a callback that follows the search

# %% [markdown]
# Opening a warehouse has a fixed cost; serving a customer from it has a delivery cost that grows with distance.
# `open[i]` is 1 when warehouse `i` is opened, and `share[i, j]` is the part of customer `j`'s demand it serves.

# %%
import numpy as np
import scipy.sparse as sp

import horatio as hz

rng = np.random.default_rng(5)
sites, customers = 15, 60
site_xy, cust_xy = rng.uniform(0, 100, (sites, 2)), rng.uniform(0, 100, (customers, 2))
demand = rng.integers(5, 40, customers).astype(float)
capacity = rng.integers(200, 450, sites).astype(float)
fixed = capacity * rng.uniform(5, 9, sites)
delivery = 0.1 * np.linalg.norm(site_xy[:, None] - cust_xy[None], axis=2) * demand      # sites × customers

# %% [markdown]
# Two-index variables are one long block, with sparse matrices picking out rows and columns.

# %%
serve_all = sp.kron(np.ones((1, sites)), sp.eye(customers), format="csr")      # per customer, over sites
load = sp.kron(sp.eye(sites), demand[None, :], format="csr")                   # per site, over customers

m = hz.Model("facility")
opened = m.add_vars(sites, vtype="B", name="open")
share = m.add_vars(sites * customers, lb=0, ub=1, name="share")
m.add_rows(serve_all, share, lo=1, hi=1, name="served")
m.add_constraint(load @ share - sp.diags(capacity) @ opened <= 0, name="capacity")
# a customer can be served only from an open site (this tightens the model a great deal)
m.add_constraint(share - sp.kron(sp.eye(sites), np.ones((customers, 1))) @ opened <= 0, name="only_open")
m.minimize(fixed @ opened + delivery.ravel() @ share)

# %% [markdown]
# A callback is called as the search goes on; here it lists each better plan found. Returning `True` from it would
# stop the search.

# %%
def follow(event):
    if event.where == "mip_solution":
        print(f"  found a plan costing {event.objective:,.0f}")


r = m.solve(callback=follow)
chosen = np.flatnonzero(r.value(opened) > 0.5)
plan = r.value(share).reshape(sites, customers)
print(r.status, f" cost {r.objective:,.0f}", " nodes", r.nodes)
print("open sites", chosen.tolist())
print("how full  ", [f"{demand @ plan[i] / capacity[i]:.0%}" for i in chosen])
