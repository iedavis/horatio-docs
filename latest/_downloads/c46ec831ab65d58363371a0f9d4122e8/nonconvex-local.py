# title: A nonconvex model from Pyomo: local optima
# summary: Solve Hock and Schittkowski's problem 71 from two starts and get two different local optima.
# type: Smooth nonlinear (NLP)
# shows: the local route, start values, duals at a local optimum

# %% [markdown]
# Neither the objective nor the constraints of this model have a convex form, so Horatio solves it with its local
# NLP engine (an interior point with exact second derivatives of the model's own functions), starting from the
# variables' `initialize` values. The message says "locally optimal": no point near the answer is better, but nothing
# is proved about points further away.

# %%
import pyomo.environ as pe


def build(start):
    m = pe.ConcreteModel()
    m.x = pe.Var(range(1, 5), bounds=(1, 5), initialize=dict(zip(range(1, 5), start)))
    m.prod = pe.Constraint(expr=m.x[1] * m.x[2] * m.x[3] * m.x[4] >= 25)
    m.sphere = pe.Constraint(expr=sum(m.x[i] ** 2 for i in range(1, 5)) == 40)
    m.obj = pe.Objective(expr=m.x[1] * m.x[4] * (m.x[1] + m.x[2] + m.x[3]) + m.x[3])
    m.dual = pe.Suffix(direction=pe.Suffix.IMPORT)
    return m


# %% [markdown]
# Two starts, two local optima: the first reaches the best known value, 17.014; the second stops at 27.146. Pyomo
# reports `optimal` for both, as it does for any local solver; the message is where Horatio says it is local.

# %%
for start in ([1, 5, 5, 1], [1, 1, 1, 5]):
    m = build(start)
    res = pe.SolverFactory("horatio").solve(m)
    print(f"start {start}: {res.solver.termination_condition}, objective {pe.value(m.obj):.7f}")
    print("  message", str(res.solver.message).replace("\\x3a", ":").split(";")[0])
    print("  x      ", [round(pe.value(m.x[i]), 5) for i in range(1, 5)])
    print("  duals  ", round(m.dual[m.prod], 6), round(m.dual[m.sphere], 6))
