# title: Limiting bad outcomes (CVaR)
# summary: Choose holdings to limit the average loss in the worst 5% of scenarios.
# type: LP
# shows: one constraint per scenario, a parameter for the required return
# %% [markdown]
# **CVaR** at 95% is the average loss in the worst 5% of cases. Over a set of return scenarios it can be minimised
# by a linear program (Rockafellar and Uryasev): with a threshold `a` and one excess `e[s] >= loss[s] - a` per
# scenario, CVaR is `a + sum(e) / (0.05 S)`.

# %%
import numpy as np

import horatio as hz

rng = np.random.default_rng(11)
n, S, tail = 20, 2000, 0.05
mean = rng.uniform(0.002, 0.012, n)                                # monthly returns
common = rng.standard_t(4, (S, 1)) * 0.03                          # a fat-tailed market
R = mean + common * rng.uniform(0.3, 1.5, n) + rng.standard_t(4, (S, n)) * 0.02

m = hz.Model("cvar")
w = m.add_vars(n, lb=0, ub=0.2, name="w")
a = m.add_var(name="threshold")
e = m.add_vars(S, lb=0, name="excess")
m.add_constraint(w.sum() == 1, name="budget")
m.add_constraint(e + R @ w + a >= 0, name="scenarios")             # e >= -R w - a
required = m.add_param("required", value=0.006)
m.add_constraint(mean @ w >= required, name="return")
m.minimize(a + e.sum() / (tail * S))

# %%
print(f"{'required return':>16s} {'CVaR':>7s} {'worst month':>12s} {'names':>6s}")
for need in [0.006, 0.007, 0.008, 0.009]:
    required.value = need
    r = m.solve()
    x = r.value(w)
    print(f"{need:16.1%} {r.objective:7.2%} {-(R @ x).min():12.2%} {int((x > 1e-6).sum()):6d}")
