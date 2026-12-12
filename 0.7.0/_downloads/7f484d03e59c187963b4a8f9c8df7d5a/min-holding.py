# title: A limited number of holdings
# summary: Hold at most 15 names, none below 1%, and pay for trading.
# type: MIQP
# shows: binary switches, linking rows, limits for one solve, gap and bound, the same model in cvxpy

# %% [markdown]
# The data: made-up shares driven by a few common factors, so their covariance is `B F B' + D`.

# %%
import numpy as np

import horatio as hz


def universe(n=60, k=5, sectors=6, seed=7):
    rng = np.random.default_rng(seed)
    B = rng.normal(0.0, 1.0, (n, k))                        # each share's factor exposures
    F = np.diag(rng.uniform(0.01, 0.04, k))                 # factor covariance (annual)
    d = rng.uniform(0.01, 0.06, n) ** 2                     # variance specific to each share
    Sigma = B @ F @ B.T + np.diag(d)
    mu = 0.02 + 0.5 * np.sqrt(np.diag(Sigma)) * rng.uniform(0.2, 0.6, n)    # expected returns
    sector = rng.integers(0, sectors, n)
    S = np.zeros((sectors, n))
    S[sector, np.arange(n)] = 1.0                           # sector membership rows
    bench = rng.uniform(0.5, 1.5, n)
    bench /= bench.sum()                                    # benchmark weights
    w0 = rng.dirichlet(np.ones(n) * 0.3)                    # current holdings
    return dict(n=n, B=B, F=F, d=d, Sigma=Sigma, mu=mu, S=S, bench=bench, w0=w0)

# %% [markdown]
# A binary `z[i]` says whether share `i` is held. The rows `0.01 z <= w <= 0.10 z` force a weight to zero when it is
# not, and to at least 1% when it is.

# %%
u = universe()
n, lam, K, cost = u["n"], 4.0, 15, 0.002
w0 = u["w0"]

m = hz.Model("min-holding")
w = m.add_vars(n, lb=0, name="w")
z = m.add_vars(n, vtype="B", name="z")
buy = m.add_vars(n, lb=0, name="buy")
sell = m.add_vars(n, lb=0, name="sell")
m.add_constraint(w.sum() == 1, name="budget")
m.add_constraint(w - buy + sell == w0, name="trades")
m.add_constraint(w - 0.10 * z <= 0, name="max_size")
m.add_constraint(w - 0.01 * z >= 0, name="min_size")
m.add_constraint(z.sum() <= K, name="max_names")
m.maximize(u["mu"] @ w - (lam / 2) * hz.quad_form(w, u["Sigma"]) - cost * (buy.sum() + sell.sum()))

# %% [markdown]
# Settings given to `solve` apply to that call only. A mixed-integer result has a bound and a gap, and no duals.

# %%
r = m.solve(time_limit=60, mip_gap=1e-4)
x = r.value(w)
held = np.flatnonzero(r.value(z) > 0.5)
print(r.status, " gap", f"{r.gap:.2%}", " nodes", r.nodes)
print("objective", round(r.objective, 6), " bound", round(r.bound, 6))
print("names held", len(held), "of at most", K, " smallest", f"{x[held].min():.2%}", " largest", f"{x[held].max():.2%}")
print("turnover  ", f"{(r.value(buy).sum() + r.value(sell).sum()):.2%}")

# %% [markdown]
# ## The same model in cvxpy
# cvxpy calls the gap setting `rel_gap`.

# %%
import cvxpy as cp

wc, zc = cp.Variable(n), cp.Variable(n, boolean=True)
prob = cp.Problem(cp.Maximize(u["mu"] @ wc - (lam / 2) * cp.quad_form(wc, u["Sigma"], assume_PSD=True)
                              - cost * cp.norm1(wc - w0)),
                  [cp.sum(wc) == 1, wc >= 0, wc <= 0.10 * zc, wc >= 0.01 * zc, cp.sum(zc) <= K])
prob.solve(solver=hz.Horatio(), rel_gap=1e-4, time_limit=60)
print("objective", round(prob.value, 6), " same names:", set(np.flatnonzero(zc.value > 0.5)) == set(held))
