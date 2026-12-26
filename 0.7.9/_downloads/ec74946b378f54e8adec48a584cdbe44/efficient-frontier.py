# title: The efficient frontier
# summary: Solve one model over a range of risk aversions to trace return against risk.
# type: QP
# shows: parameters, re-solving, reading quadratic expressions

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
# A **parameter** is a number in the model that you set between solves. Here it is `gamma`, the weight on risk in
# `maximise mu'w - gamma * w' Sigma w`.

# %%
u = universe(n=40)
n = u["n"]

m = hz.Model("frontier")
w = m.add_vars(n, lb=0, ub=0.15, name="w")
m.add_constraint(w.sum() == 1, name="budget")
gamma = m.add_param("gamma", value=1.0)
m.maximize(u["mu"] @ w - gamma * hz.quad_form(w, u["Sigma"]))

print(f"{'gamma':>7s} {'return':>8s} {'volatility':>11s} {'names':>6s}")
points = []
for g in [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]:
    gamma.value = g
    r = m.solve()
    x = r.value(w)
    ret, vol = u["mu"] @ x, np.sqrt(x @ u["Sigma"] @ x)
    points.append((vol, ret))
    print(f"{g:7.2f} {ret:8.2%} {vol:11.2%} {int((x > 1e-5).sum()):6d}")

# %% [markdown]
# Drawn with a few lines of SVG; any plotting library would do.

# %%
class Frontier:
    def _repr_html_(self):
        xs, ys = np.array(points).T
        px = 40 + 420 * (xs - xs.min()) / np.ptp(xs)
        py = 230 - 200 * (ys - ys.min()) / np.ptp(ys)
        line = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(px, py))
        dots = "".join(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="#2962ff"/>' for a, b in zip(px, py))
        return ('<svg viewBox="0 0 480 270" width="480" fill="#888" font-size="12">'
                '<path d="M40 20V230H460" stroke="#888" fill="none"/>'
                f'<polyline points="{line}" stroke="#2962ff" stroke-width="2" fill="none"/>{dots}'
                f'<text x="36" y="230" text-anchor="end">{ys.min():.1%}</text>'
                f'<text x="36" y="34" text-anchor="end">{ys.max():.1%}</text>'
                f'<text x="40" y="250">{xs.min():.1%}</text><text x="425" y="250">{xs.max():.1%}</text>'
                '<text x="215" y="265">volatility</text><text x="46" y="16">expected return</text></svg>')


Frontier()
