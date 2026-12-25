# title: A convex mixed-integer nonlinear model from Pyomo
# summary: Build units with diminishing returns (log terms) and binaries; Horatio proves the answer optimal.
# type: Convex nonlinear, mixed-integer
# shows: log terms recognised as convex, an exact answer with a bound

# %% [markdown]
# Choose which of four units to build and how hard to run each, to meet a demand at the least cost. A unit's output
# has diminishing returns, `log(1 + x)`, so the model is convex but not linear. Horatio recognises the convex form
# (an exponential cone for each log), so the answer is proved best, as for a MILP, not a local one.

# %%
import pyomo.environ as pe

units = range(4)
fixed = [10.0, 14.0, 9.0, 12.0]
unit_cost = [1.0, 0.6, 1.4, 0.8]
a = [3.0, 4.0, 2.5, 3.5]
cap = [8.0, 10.0, 6.0, 9.0]
demand = 12.0

m = pe.ConcreteModel()
m.y = pe.Var(units, within=pe.Binary)
m.x = pe.Var(units, bounds=(0, None))
m.out = pe.Constraint(expr=sum(a[k] * pe.log(1 + m.x[k]) for k in units) >= demand)
m.link = pe.Constraint(units, rule=lambda m, k: m.x[k] <= cap[k] * m.y[k])
m.cost = pe.Objective(expr=sum(fixed[k] * m.y[k] + unit_cost[k] * m.x[k] for k in units))

res = pe.SolverFactory("horatio").solve(m)
print("termination", res.solver.termination_condition)
print("message    ", str(res.solver.message).replace("\\x3a", ":"))  # Pyomo shows a colon as \x3a
for k in units:
    if pe.value(m.y[k]) > 0.5:
        print(f"unit {k}: run at {pe.value(m.x[k]):.4f}, output {a[k] * pe.log(1 + pe.value(m.x[k])):.4f}")
