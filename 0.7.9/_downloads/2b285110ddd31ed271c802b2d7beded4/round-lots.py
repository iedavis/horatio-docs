# title: Trading in round lots
# summary: Turn target weights into an order of whole lots that stays within the cash available.
# type: MIQP
# shows: integer variables, expressions in data units, comparing with simple rounding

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
# A target portfolio asks for fractions of a lot. We want whole numbers of 100-share lots, no more than the cash
# there is, with as little extra risk relative to the target as possible.

# %%
u = universe(n=15, k=3)
n = u["n"]
rng = np.random.default_rng(2)
price = rng.uniform(5, 120, n).round(2)
capital = 250_000.0
target = rng.dirichlet(np.ones(n) * 2)
lot_weight = 100 * price / capital                 # the weight one lot of each share adds
L = np.linalg.cholesky(u["Sigma"])


def error(w):
    """Tracking error of weights w against the target (annual)."""
    return np.sqrt((w - target) @ u["Sigma"] @ (w - target))


# %% [markdown]
# `lots` is a general integer (`vtype="I"`). The weights are an expression in it, and the cash left over is charged
# lightly so that money is not left idle without reason.

# %%
m = hz.Model("round-lots")
lots = m.add_vars(n, lb=0, vtype="I", name="lots")
w = lot_weight * lots
m.add_constraint(w.sum() <= 1, name="cash")
m.minimize(hz.sum_squares(L.T @ (w - target)) + 0.001 * (1 - w.sum()))

r = m.solve()
order = r.value(lots).round().astype(int)
print(r.status, " lots", order.tolist())
print("invested      ", f"{lot_weight @ order:.3%}")
print("tracking error", f"{error(lot_weight * order):.4%}")

# %% [markdown]
# For comparison, rounding each target to the nearest lot:

# %%
rounded = np.round(target / lot_weight)
print("invested      ", f"{lot_weight @ rounded:.3%}", "(over 100% means more cash than there is)")
print("tracking error", f"{error(lot_weight * rounded):.4%}")
