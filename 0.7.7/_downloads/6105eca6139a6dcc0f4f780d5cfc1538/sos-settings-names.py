# title: SOS sets, settings and names from Pyomo
# summary: A piecewise-linear cost (SOS2) and a choice of size (SOS1), with solver settings and named constraints.
# type: MILP
# shows: SOSConstraint, opt.options, symbolic_solver_labels, an unknown setting

# %% [markdown]
# A cost that is cheaper per unit as the quantity grows, written with an SOS2 set over the breakpoints' weights, and
# a choice of one of three sizes as an SOS1 set.

# %%
import pyomo.environ as pe

qk = [0.0, 10.0, 25.0, 50.0]          # breakpoints of quantity
ck = [0.0, 30.0, 60.0, 85.0]          # cost at each breakpoint
sizes = {"small": (20.0, 5.0), "medium": (35.0, 9.0), "large": (60.0, 14.0)}   # capacity, fixed cost
need = 30.0

m = pe.ConcreteModel()
m.K = pe.RangeSet(0, len(qk) - 1)
m.w = pe.Var(m.K, bounds=(0, 1))
m.S = pe.Set(initialize=list(sizes))
m.z = pe.Var(m.S, bounds=(0, 1))
m.q = pe.Var(bounds=(0, None))
m.convex_comb = pe.Constraint(expr=sum(m.w[k] for k in m.K) == 1)
m.quantity = pe.Constraint(expr=m.q == sum(qk[k] * m.w[k] for k in m.K))
m.one_size = pe.Constraint(expr=sum(m.z[s] for s in m.S) == 1)
m.capacity = pe.Constraint(expr=m.q <= sum(sizes[s][0] * m.z[s] for s in m.S))
m.need = pe.Constraint(expr=m.q >= need)
m.pieces = pe.SOSConstraint(var=m.w, sos=2)
m.pick = pe.SOSConstraint(var=m.z, sos=1)
m.cost = pe.Objective(expr=sum(ck[k] * m.w[k] for k in m.K) + sum(sizes[s][1] * m.z[s] for s in m.S))

# %% [markdown]
# `opt.options` passes any Horatio setting. `symbolic_solver_labels=True` writes the model's names beside the file,
# so Horatio's messages name constraints by their Pyomo names.

# %%
opt = pe.SolverFactory("horatio")
opt.options["time_limit"] = 30
opt.options["mip_gap"] = 1e-6
res = opt.solve(m, symbolic_solver_labels=True)
print(res.solver.termination_condition, " cost", round(pe.value(m.cost), 6), " quantity", round(pe.value(m.q), 6),
      " size", [s for s in m.S if pe.value(m.z[s]) > 0.5])

# %% [markdown]
# A setting Horatio does not know is reported, not ignored.

# %%
opt.options["no_such_setting"] = 1
res = opt.solve(m, load_solutions=False)
print(res.solver.termination_condition, "|", str(res.solver.message).replace("\\x3a", ":"))
