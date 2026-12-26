# title: A small market equilibrium
# summary: Find the price at which supply meets demand, where each producer sells only if the price covers its cost.
# type: MPEC (complementarity), solved as a MILP
# shows: add_complementarity, a model with no objective, a change of data

# %% [markdown]
# Three producers sell into one market. Producer `i`'s cost of one more unit rises with its output `q[i]`:
# `c[i] + d[i]·q[i]`. Buyers take `a - b·p` units at price `p`. In equilibrium:
#
# - each producer either makes nothing, or makes just enough that its cost of one more unit equals the price:
#   `q[i] >= 0`, `c[i] + d[i]·q[i] - p >= 0`, and at least one of the two holds with equality;
# - the price is zero only if there is more supply than buyers want, and otherwise supply meets demand:
#   `p >= 0`, `sum(q) - (a - b·p) >= 0`, one of them with equality.
#
# These "one or the other" pairs are **complementarity constraints**. `add_complementarity(c1, c2)` pairs the rows of
# two inequalities. Horatio chooses the side held with equality with a binary per pair, using the variables' bounds,
# so each variable needs finite bounds.

# %%
import numpy as np

import horatio as hz

c = np.array([10.0, 20.0, 40.0])
d = np.array([1.0, 2.0, 1.0])
b = 2.0


def equilibrium(a):
    m = hz.Model("market")
    q = m.add_vars(3, lb=0, ub=200, name="q")
    p = m.add_var(lb=0, ub=200, name="price")
    m.add_complementarity(q >= 0, c + np.diag(d) @ q - p >= 0, name="producers")
    m.add_complementarity(p >= 0, q.sum() - (a - b * p) >= 0, name="market")
    r = m.solve()                                          # no objective: any point that meets the rows
    print(f"demand {a:.0f} - {b:.0f}p: {r.status.name}, price {r.value(p):.4f}")
    print("  output", r.value(q).round(4).tolist(), " sold", round(float(r.value(q).sum()), 4))
    return r.value(p)


price = equilibrium(100)

# %% [markdown]
# The third producer's cost starts at 40, above the price, so it makes nothing. The first two make output where
# their cost meets the price: by hand, `p - 10 + (p - 20)/2 = 100 - 2p` gives `p = 120/3.5`.

# %%
print(f"by hand: {120 / 3.5:.4f}")

# %% [markdown]
# With more buyers the price passes 40 and the third producer comes in:

# %%
price = equilibrium(140)
print(f"by hand: {200 / 4.5:.4f}")
