# title: The travelling salesman
# summary: The shortest round trip through 40 points, adding constraints only as they are needed.
# type: MILP
# shows: adding constraints between solves, a model with far too many rules to write out

# %% [markdown]
# One binary per pair of points: 1 when the trip goes directly between them. Every point has two edges. That alone
# allows several separate small loops, and there are too many possible loops to forbid in advance. So: solve, find
# the loops, forbid exactly those, and solve again.

# %%
import numpy as np

import horatio as hz

rng = np.random.default_rng(12)
n = 40
xy = rng.uniform(0, 100, (n, 2))
i, j = np.triu_indices(n, 1)
length = np.linalg.norm(xy[i] - xy[j], axis=1)
E = len(i)

m = hz.Model("tour")
edge = m.add_vars(E, vtype="B", name="edge")
degree = np.zeros((n, E))
degree[i, np.arange(E)] = 1
degree[j, np.arange(E)] = 1
m.add_constraint(degree @ edge == 2, name="two_edges")
m.minimize(length @ edge)


def loops(chosen):
    """The separate loops formed by the chosen edges."""
    near = {p: [] for p in range(n)}
    for a, b in zip(i[chosen], j[chosen]):
        near[a].append(b)
        near[b].append(a)
    left, found = set(range(n)), []
    while left:
        loop = [min(left)]
        while True:
            left.discard(loop[-1])
            step = [q for q in near[loop[-1]] if q in left]
            if not step:
                break
            loop.append(step[0])
        found.append([int(p) for p in loop])
    return found


# %% [markdown]
# A set of points forming its own loop must instead have at least two edges leaving it.

# %%
rounds = 0
while True:
    r = m.solve()
    found = loops(r.value(edge) > 0.5)
    rounds += 1
    print(f"round {rounds}: length {r.objective:7.2f} in {len(found)} loop(s)")
    if len(found) == 1:
        break
    for loop in found:
        inside = np.isin(i, loop)
        crossing = (inside != np.isin(j, loop)).astype(float)
        m.add_constraint(crossing @ edge >= 2)
tour = found[0]

# %%
class Map:
    def _repr_html_(self):
        points = " ".join(f"{4 * xy[p, 0]:.1f},{4 * xy[p, 1]:.1f}" for p in tour + tour[:1])
        dots = "".join(f'<circle cx="{4 * a:.1f}" cy="{4 * b:.1f}" r="4" fill="#2962ff"/>' for a, b in xy)
        return ('<svg viewBox="-10 -10 420 420" width="420">'
                f'<polyline points="{points}" stroke="#888" stroke-width="2" fill="none"/>{dots}</svg>')


Map()
