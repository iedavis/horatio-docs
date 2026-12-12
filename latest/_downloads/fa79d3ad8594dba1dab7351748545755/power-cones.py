# title: Fitting with other powers
# summary: Fit a line by penalising errors to the power 1, 1.5 or 2, and see how outliers pull it.
# type: Power cone, LP, QP
# shows: pow, abs, sum_squares

# %% [markdown]
# Least squares squares each error, so a few bad points can drag the line a long way. A smaller power is less
# sensitive. `|e|^1.5` is a **power cone**.

# %%
import numpy as np

import horatio as hz

rng = np.random.default_rng(21)
x = np.linspace(0, 10, 40)
y = 2.0 * x + 3.0 + rng.normal(0, 1, len(x))
y[-5:] -= 25                                  # five bad readings
A = np.c_[x, np.ones_like(x)]

print("power   slope  intercept   (true line: 2 and 3)")
for power in [2.0, 1.5, 1.0]:
    m = hz.Model("fit")
    line = m.add_vars(2, name="line")
    error = A @ line - y
    if power == 2.0:
        m.minimize(hz.sum_squares(error))
    else:
        t = m.add_vars(len(x), lb=0, name="t")
        m.add_constraint((hz.abs(error) if power == 1.0 else hz.pow(error, power)) <= t)
        m.minimize(t.sum())
    r = m.solve()
    slope, intercept = r.value(line)
    print(f"{power:5.1f}{slope:8.3f}{intercept:11.3f}")
