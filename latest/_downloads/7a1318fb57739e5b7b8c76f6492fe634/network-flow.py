# title: Network flow
# summary: Send goods through a road network at least cost, then find a shortest path with the same model.
# type: LP
# shows: an incidence matrix, whole-number answers from a linear program, prices at the nodes

# %% [markdown]
# A grid of towns joined by one-way roads. Each road has a cost per truck and a limit on trucks. Trucks leave two
# depots and must arrive at three shops.

# %%
import numpy as np
import scipy.sparse as sp

import horatio as hz

side = 5
node = np.arange(side * side).reshape(side, side)
pairs = ([(a, b) for a, b in zip(node[:, :-1].ravel(), node[:, 1:].ravel())]      # east-west
         + [(a, b) for a, b in zip(node[:-1, :].ravel(), node[1:, :].ravel())])   # north-south
arcs = pairs + [(b, a) for a, b in pairs]                                        # both directions

rng = np.random.default_rng(8)
cost = rng.integers(1, 10, len(arcs)).astype(float)
limit = rng.integers(5, 15, len(arcs)).astype(float)

# %% [markdown]
# The **incidence matrix** has a column per road, with +1 at the town it leaves and -1 at the town it enters. Then
# `incidence @ flow` is what each town sends out, net.

# %%
tail, head = np.array(arcs).T
cols = np.arange(len(arcs))
incidence = sp.csr_matrix((np.r_[np.ones(len(arcs)), -np.ones(len(arcs))],
                           (np.r_[tail, head], np.r_[cols, cols])), shape=(side * side, len(arcs)))

supply = np.zeros(side * side)
supply[[node[0, 0], node[4, 0]]] = [12, 10]                 # depots
supply[[node[0, 4], node[2, 4], node[4, 4]]] = [-8, -9, -5]  # shops

m = hz.Model("flow")
flow = m.add_vars(len(arcs), lb=0, ub=limit, name="flow")
balance = m.add_rows(incidence, flow, lo=supply, hi=supply, name="balance")
m.minimize(cost @ flow)

r = m.solve()
x = r.value(flow)
print(r.status, " cost", round(r.objective, 2))
print("roads used", int((x > 1e-6).sum()), "of", len(arcs))
print("every flow a whole number:", np.allclose(x, x.round()))
# the dual of a town's balance is its price; a difference of prices is what moving a truck between them is worth
price = r.dual(balance)
shops = [node[0, 4], node[2, 4], node[4, 4]]
print("one truck fewer from the first depot to each shop saves", price[node[0, 0]] - price[shops])

# %% [markdown]
# With whole-number supplies and limits, a network problem has a whole-number answer, so no integer variables are
# needed.
#
# A price holds for one side of a change. Here one truck *more* would cost a little above it, because a cheap road is
# already full.
#
# ## Shortest path
# Send one unit from one corner to the other, with no limits: the roads it takes are the cheapest route.

# %%
route = np.zeros(side * side)
route[node[0, 0]], route[node[4, 4]] = 1, -1
m.set_constraint_bounds(balance, lo=route, hi=route)
m.set_bounds(flow, ub=1)
r = m.solve()
used = {arcs[i][0]: arcs[i][1] for i in np.flatnonzero(r.value(flow) > 0.5)}
path = [int(node[0, 0])]
while path[-1] in used:
    path.append(int(used[path[-1]]))
print("cost", round(r.objective, 2))
print("path", [divmod(p, side) for p in path])
