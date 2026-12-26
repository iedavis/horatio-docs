# title: Tracking a benchmark with a turnover limit
# summary: Move a holding towards a benchmark while trading no more than 20% of it.
# type: QP
# shows: sum_squares, vstack, variables for trades, the same model in cvxpy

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
# Minimise the tracking variance `(w - b)'(B F B' + D)(w - b)` against benchmark weights `b`. Purchases and sales
# from the current holding `w0` are variables of their own, so their total can be limited.

# %%
u = universe()
n = u["n"]
b, w0 = u["bench"], u["w0"]
G = (u["B"] @ np.linalg.cholesky(u["F"])).T       # factor part: ||G (w - b)||^2
Dh = np.diag(np.sqrt(u["d"]))                     # specific part: ||Dh (w - b)||^2
limit = 0.20

m = hz.Model("tracking")
w = m.add_vars(n, lb=0, name="w")
buy = m.add_vars(n, lb=0, name="buy")
sell = m.add_vars(n, lb=0, name="sell")
m.add_constraint(w.sum() == 1, name="budget")
m.add_constraint(w - buy + sell == w0, name="trades")
turnover = m.add_constraint(buy.sum() + sell.sum() <= limit, name="turnover")
active = w - b
m.minimize(hz.sum_squares(hz.vstack([G @ active, Dh @ active])))

r = m.solve()
x = r.value(w)
print(r.status)
print("tracking error", f"{np.sqrt(r.objective):.4%}", "(annual)")
print("turnover used ", f"{(r.value(buy).sum() + r.value(sell).sum()):.2%}", "of", f"{limit:.0%}")
print("turnover dual ", np.round(r.dual(turnover), 6), "(change in tracking variance per extra unit of turnover)")

# %% [markdown]
# ## The same model in cvxpy

# %%
import cvxpy as cp

wc = cp.Variable(n)
prob = cp.Problem(cp.Minimize(cp.sum_squares(G @ (wc - b)) + cp.sum_squares(Dh @ (wc - b))),
                  [cp.sum(wc) == 1, wc >= 0, cp.norm1(wc - w0) <= limit])
prob.solve(solver=hz.Horatio())
print("tracking error", f"{np.sqrt(prob.value):.4%}", " largest weight difference", f"{np.abs(wc.value - x).max():.1e}")
