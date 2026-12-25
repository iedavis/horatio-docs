# title: Sudoku
# summary: Solve a Sudoku as a 0-1 integer program, then change the puzzle and run it again.
# type: MILP (feasibility)
# shows: a large block of binaries, rules as matrix rows, drawing the answer

# %% [markdown]
# ## The puzzle
# A dot is an empty cell.

# %%
import numpy as np
import horatio as hz

PUZZLE = """
53..7....
6..195...
.98....6.
8...6...3
4..8.3..1
7...2...6
.6....28.
...419..5
....8..79
"""
grid = PUZZLE.split()

# %% [markdown]
# ## The model
# One binary `x[r, c, v]` per cell and digit, 1 when cell (r, c) holds digit v + 1. The given digits are fixed by a lower bound of 1.

# %%
def k(r, c, v):
    return 81 * r + 9 * c + v                     # position of x[r, c, v] in the block


# lower bounds: 1 for the given digits, 0 elsewhere
lb = np.zeros(729)
for r, line in enumerate(grid):
    for c, ch in enumerate(line):
        if ch != ".":
            lb[k(r, c, int(ch) - 1)] = 1.0

# %% [markdown]
# Each rule says that nine of the binaries add up to 1: one digit per cell, and each digit once in every row, column and 3 x 3 box.

# %%
# one row of a 0-1 matrix per rule; each row picks the nine binaries that must add up to 1
def rule_rows(groups):
    M = np.zeros((len(groups), 729))
    for i, members in enumerate(groups):
        M[i, members] = 1.0
    return M

cells = rule_rows([[k(r, c, v) for v in range(9)] for r in range(9) for c in range(9)])
rows = rule_rows([[k(r, c, v) for c in range(9)] for r in range(9) for v in range(9)])
cols = rule_rows([[k(r, c, v) for r in range(9)] for c in range(9) for v in range(9)])
boxes = rule_rows([[k(3 * br + i, 3 * bc + j, v) for i in range(3) for j in range(3)]
                   for br in range(3) for bc in range(3) for v in range(9)])

# %%
m = hz.Model("sudoku")
x = m.add_vars(729, lb=lb, ub=1, vtype="B", name="x")
m.add_constraint(cells @ x == 1, name="one_digit_per_cell")
m.add_constraint(rows @ x == 1, name="digit_once_per_row")
m.add_constraint(cols @ x == 1, name="digit_once_per_column")
m.add_constraint(boxes @ x == 1, name="digit_once_per_box")
m.minimize(x.sum())                               # 81 for every filled grid: only feasibility matters

# %% [markdown]
# ## Solve

# %%
r = m.solve()
print(r.status, " nodes", r.nodes)

# %%
solved = r.value(x).reshape(9, 9, 9).argmax(axis=2) + 1

def cell(i, j):
    given = grid[i][j] != "."
    edge = lambda n: "3px" if n % 3 == 0 else "1px"
    return (f'<td style="width:34px;height:34px;text-align:center;font-size:18px;'
            f'border-style:solid;border-color:#888;'
            f'border-width:{edge(i)} {edge(j + 1)} {edge(i + 1)} {edge(j)};'
            f'{"font-weight:bold" if given else "color:#2962ff"}">{solved[i, j]}</td>')


class Grid:
    def _repr_html_(self):
        return ('<table style="border-collapse:collapse;width:auto">'
                + "".join("<tr>" + "".join(cell(i, j) for j in range(9)) + "</tr>" for i in range(9))
                + "</table>")


Grid()

# %% [markdown]
# **Try it:** change a given digit above and run again. If the puzzle has no solution, the status says so.
