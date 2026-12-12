# title: Mean-variance with sector limits
# summary: Balance expected return against risk, with a cap on each share and a range for each sector.
# type: QP
# shows: quad_form, ranged rows, duals, the same model in cvxpy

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
# Choose weights `w` to
#
# - maximise `mu'w - (lambda/2) w' Sigma w`
# - with `sum(w) = 1` and `0 <= w <= 5%`
# - and each sector between 5% and 30%.

# %%
u = universe()
n, lam = u["n"], 4.0

m = hz.Model("mean-variance")
w = m.add_vars(n, lb=0, ub=0.05, name="w")
budget = m.add_constraint(w.sum() == 1, name="budget")
sectors = m.add_constraint(u["S"] @ w, lo=0.05, hi=0.30, name="sectors")
m.maximize(u["mu"] @ w - (lam / 2) * hz.quad_form(w, u["Sigma"]))

r = m.solve()
x = r.value(w)
print(r.status, " objective", round(r.objective, 8))
print("names held    ", int((x > 1e-6).sum()), " at the 5% cap:", int((x > 0.05 - 1e-7).sum()))
print("sector weights", np.round(u["S"] @ x, 4))

# %% [markdown]
# The duals price each limit: the budget dual is the objective gained per extra unit invested, and a sector dual is
# non-zero where that sector's limit binds.

# %%
print("budget dual ", np.round(r.dual(budget), 6))
print("sector duals", np.round(r.dual(sectors), 6))

# %% [markdown]
# ## The same model in cvxpy

# %%
import cvxpy as cp

wc = cp.Variable(n)
prob = cp.Problem(cp.Maximize(u["mu"] @ wc - (lam / 2) * cp.quad_form(wc, u["Sigma"], assume_PSD=True)),
                  [cp.sum(wc) == 1, wc >= 0, wc <= 0.05, u["S"] @ wc >= 0.05, u["S"] @ wc <= 0.30])
prob.solve(solver=hz.Horatio())
print("objective", round(prob.value, 8), " largest weight difference", f"{np.abs(wc.value - x).max():.1e}")
