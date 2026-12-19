# title: The .nl file in Python
# summary: Read the file Pyomo writes with horatio.read, for Horatio's own status words and the search's counts.
# type: Convex and nonconvex, mixed-integer
# shows: m.write, horatio.read, route and reason, LocalProblem

# %% [markdown]
# Pyomo turns Horatio's answer into a termination condition and values. Reading the same `.nl` file in Python gives
# Horatio's own result: which route took the model, status words that say whether an answer is proved (`Optimal`) or
# local (`LocallyOptimal`), the bound and gap, and for the search over integers how it went.

# %%
import pyomo.environ as pe

import horatio as hz

convex = pe.ConcreteModel()
convex.x = pe.Var(range(3), bounds=(0, 4))
convex.y = pe.Var(within=pe.Binary)
convex.c = pe.Constraint(expr=sum(convex.x[i] ** 2 for i in range(3)) <= 4 + 6 * convex.y)
convex.o = pe.Objective(expr=-sum((i + 1) * convex.x[i] for i in range(3)) + 3 * convex.y)
convex.write("convex.nl", io_options={"symbolic_solver_labels": True})

p = hz.read("convex.nl")
r = p.solve()
print(type(p).__name__, r["status"], " objective", round(r["objective"], 6), " gap", r["gap"])

# %% [markdown]
# A nonconvex model with an integer goes to the local route: `horatio.read` gives a `LocalProblem`, whose `reason`
# says why the exact route does not take it, and whose result says how the search went.

# %%
nc = pe.ConcreteModel()
nc.x = pe.Var(bounds=(0, 3), initialize=2.5)
nc.k = pe.Var(within=pe.Integers, bounds=(0, 3))
nc.c = pe.Constraint(expr=nc.x + nc.k >= 1)
nc.o = pe.Objective(expr=pe.sin(nc.x) + nc.k)
nc.write("nonconvex.nl", io_options={"symbolic_solver_labels": True})

p = hz.read("nonconvex.nl")
print(type(p).__name__, "|", p.reason.split(": ", 1)[1])
r = p.solve()
print(r["status"], " objective", round(r["objective"], 8), " bound", r["bound"])
print(r["reason"])
print({k: r[k] for k in ("nodes", "solutions", "pruned_infeasible", "dropped_numerical")})
