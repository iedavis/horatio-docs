# title: Highest return under a risk limit
# summary: Maximise expected return while keeping volatility below 8%.
# type: SOCP
# shows: norm2 cone constraints, a cone's dual, the same model in cvxpy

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
# `sqrt(w' Sigma w) <= 8%` is a **second-order cone**: with `Sigma = L L'`, it reads `norm2(L' w) <= 0.08`.

# %%
u = universe()
n, vol = u["n"], 0.08
L = np.linalg.cholesky(u["Sigma"])

m = hz.Model("max-return")
w = m.add_vars(n, lb=0, ub=0.08, name="w")
m.add_constraint(w.sum() == 1, name="budget")
risk = m.add_constraint(hz.norm2(L.T @ w) <= vol, name="risk")
m.maximize(u["mu"] @ w)

r = m.solve()
x = r.value(w)
print(r.status)
print("expected return", f"{r.objective:.4%}")
print("volatility     ", f"{np.sqrt(x @ u['Sigma'] @ x):.4%}", "limit", f"{vol:.0%}")
print("risk dual      ", round(float(r.dual(risk)), 6), "(expected return per extra unit of volatility)")

# %% [markdown]
# ## The same model in cvxpy

# %%
import cvxpy as cp

wc = cp.Variable(n)
prob = cp.Problem(cp.Maximize(u["mu"] @ wc), [cp.sum(wc) == 1, wc >= 0, wc <= 0.08, cp.norm(L.T @ wc) <= vol])
prob.solve(solver=hz.Horatio())
print("expected return", f"{prob.value:.4%}", " largest weight difference", f"{np.abs(wc.value - x).max():.1e}")
