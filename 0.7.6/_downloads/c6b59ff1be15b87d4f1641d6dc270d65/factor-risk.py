# title: A factor risk model
# summary: Keep the covariance in factor form, so that large universes stay small to store and solve.
# type: QCQP (conic)
# shows: add_factor_quad, a risk limit and its dual, new risk data on the same model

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
# With 1,000 shares the full covariance matrix has a million entries. In factor form, `B F B' + D`, it needs only
# the exposures `B`, a small `F`, and one variance per share. `add_factor_quad(t, w, B, F, d)` states
# `w'(B F B' + D) w <= t` without ever forming the large matrix.

# %%
u = universe(n=1000, k=10)
n = u["n"]

m = hz.Model("factor-risk")
w = m.add_vars(n, lb=0, ub=0.02, name="w")
t = m.add_var(lb=0, ub=0.05 ** 2, name="variance")          # volatility at most 5%
m.add_constraint(w.sum() == 1, name="budget")
risk = m.add_factor_quad(t, w, u["B"], u["F"], u["d"], name="risk")
m.maximize(u["mu"] @ w)

r = m.solve()
x = r.value(w)
print(r.status)
print("expected return", f"{r.objective:.3%}")
print("volatility     ", f"{np.sqrt(x @ u['Sigma'] @ x):.3%}")
print("names held     ", int((x > 1e-6).sum()), "of", n)
print("risk dual      ", round(float(r.dual(risk)), 2))

# %% [markdown]
# ## New risk data
# When the risk model is re-estimated, replace its numbers on the model you have. Here every factor becomes more
# volatile.

# %%
m.set_factor_data(risk, f=u["F"] * 1.5)
r = m.solve()
print(r.status, " expected return now", f"{r.objective:.3%}")
