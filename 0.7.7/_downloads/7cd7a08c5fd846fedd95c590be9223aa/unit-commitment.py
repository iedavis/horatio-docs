# title: Unit commitment
# summary: Choose which power stations run in each hour of a day, and how hard.
# type: MILP
# shows: on/off and start-up variables, ramp limits, reserve

# %% [markdown]
# Each station has a cost per MWh, a cost per hour just for being on, a cost to start, a minimum and maximum output,
# and a limit on how fast it can change. Demand must be met every hour, with 10% spare capacity switched on.

# %%
import numpy as np

import horatio as hz

names = ["nuclear", "coal", "gas", "gas peaker", "hydro"]
low = np.array([400, 150, 100, 20, 30.0])
high = np.array([600, 400, 300, 150, 120.0])
energy = np.array([12, 30, 45, 90, 8.0])            # per MWh
fixed = np.array([2000, 900, 500, 200, 100.0])      # per hour on
start = np.array([20000, 6000, 1500, 300, 100.0])   # per start
ramp = np.array([50, 100, 200, 150, 120.0])         # MW per hour

hours = 24
demand = 750 + 300 * np.sin((np.arange(hours) - 8) * np.pi / 12) + 120 * np.exp(-((np.arange(hours) - 18) ** 2) / 4)
U, H = len(names), hours

# %% [markdown]
# Variables are units × hours, stored row by row; `previous` moves a unit's row one hour along.

# %%
m = hz.Model("commitment")
on = m.add_vars(U * H, vtype="B", name="on")
started = m.add_vars(U * H, lb=0, ub=1, name="started")
power = m.add_vars(U * H, lb=0, name="power")


def per_hour(values):
    return np.repeat(values, H)


total = np.kron(np.ones((1, U)), np.eye(H))                  # sum over units, one row per hour
previous = np.kron(np.eye(U), np.eye(H, k=-1))               # the same unit, one hour earlier

m.add_constraint(total @ power == demand, name="demand")
m.add_constraint(np.kron(high, np.eye(H)) @ on >= 1.1 * demand, name="reserve")
m.add_constraint(power - np.diag(per_hour(high)) @ on <= 0, name="max_output")
m.add_constraint(power - np.diag(per_hour(low)) @ on >= 0, name="min_output")
m.add_constraint(started - on + previous @ on >= 0, name="starts")
later = np.ones(U * H)
later[::H] = 0                                               # no ramp limit into the first hour
step = np.diag(later) @ (np.eye(U * H) - previous)
# a station may always go to or from its minimum output when it switches
allowance = per_hour(np.maximum(ramp, low))
m.add_constraint(step @ power <= allowance, name="ramp_up")
m.add_constraint(step @ power >= -allowance, name="ramp_down")
m.minimize(per_hour(energy) @ power + per_hour(fixed) @ on + per_hour(start) @ started)

r = m.solve(mip_gap=1e-3, time_limit=60)
p = r.value(power).reshape(U, H).round() + 0.0
print(r.status, f" cost {r.objective:,.0f}", f" gap {r.gap:.2%}")
print("hour " + "".join(f"{n:>12s}" for n in names))
for h in range(0, H, 3):
    print(f"{h:4d} " + "".join(f"{p[u, h]:12.0f}" for u in range(U)))
