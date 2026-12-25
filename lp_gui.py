"""GUI for the graphical method solver. Run:  python lp_gui.py"""
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from lp_solver import Constraint, solve, format_report


def draw(ax, c1, c2, cons, result):
    """Draw constraint lines, feasible region, corner points and objective line."""
    ax.clear()
    pts = [v for x, y, _ in result.vertices for v in (x, y)]
    for k in cons:
        pts += [k.rhs / coef for coef in (k.a, k.b) if coef != 0 and k.rhs / coef > 0]
    limit = max(pts, default=10) * 1.2 or 10

    grid = np.linspace(0, limit, 500)
    X, Y = np.meshgrid(grid, grid)
    mask = np.ones_like(X, dtype=bool)
    for k in cons:
        v = k.a * X + k.b * Y
        if k.sign == "<=":
            mask &= v <= k.rhs + 1e-9
        elif k.sign == ">=":
            mask &= v >= k.rhs - 1e-9
    # an equality makes the region a segment, so it is drawn as a line instead
    equalities = [k for k in cons if k.sign == "="]
    if result.status != "infeasible" and not equalities:
        ax.contourf(X, Y, mask.astype(float), levels=[0.5, 1.5],
                    colors=["#9ecae1"], alpha=0.6)
        ax.plot([], [], color="#9ecae1", lw=8, label="Feasible region")

    for i, k in enumerate(cons, 1):
        label = f"C{i}: {k.a:g}x1 + {k.b:g}x2 {k.sign} {k.rhs:g}"
        if abs(k.b) > 1e-12:
            ax.plot(grid, (k.rhs - k.a * grid) / k.b, color=f"C{(i - 1) % 10}", label=label)
        else:
            ax.axvline(k.rhs / k.a, color=f"C{(i - 1) % 10}", label=label)

    if equalities and len(result.vertices) > 1:
        ax.plot([v[0] for v in result.vertices], [v[1] for v in result.vertices],
                color="#3182bd", lw=5, alpha=0.6, label="Feasible region")

    for x, y, z in result.vertices:
        ax.plot(x, y, "ko", ms=5)
        ax.annotate(f"({x:.3g}, {y:.3g})\nZ={z:.4g}", (x, y),
                    xytext=(6, 6), textcoords="offset points", fontsize=8)

    if result.optimal:
        x, y = result.optimal[0]
        ax.plot(x, y, "r*", ms=18, zorder=5, label="Optimal point")
        if abs(c2) > 1e-12:
            ax.plot(grid, (result.z - c1 * grid) / c2, "r--", label="Objective line")
        elif abs(c1) > 1e-12:
            ax.axvline(result.z / c1, color="r", ls="--", label="Objective line")

    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    titles = {"optimal": "Optimal solution found", "multiple": "Multiple optimal solutions",
              "unbounded": "Unbounded problem", "infeasible": "Infeasible problem"}
    ax.set_title(titles[result.status])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("LP Graphical Method Solver")
        self.geometry("1100x700")
        self.rows = []

        left = ttk.Frame(self, padding=10)
        left.pack(side="left", fill="y")

        obj = ttk.LabelFrame(left, text="Objective function", padding=8)
        obj.pack(fill="x")
        self.kind = tk.StringVar(value="Maximize")
        ttk.Combobox(obj, textvariable=self.kind, values=["Maximize", "Minimize"],
                     state="readonly", width=10).grid(row=0, column=0)
        ttk.Label(obj, text=" Z = ").grid(row=0, column=1)
        self.c1 = self._entry(obj, "3", 0, 2)
        ttk.Label(obj, text="x1 + ").grid(row=0, column=3)
        self.c2 = self._entry(obj, "5", 0, 4)
        ttk.Label(obj, text="x2").grid(row=0, column=5)

        self.box = ttk.LabelFrame(left, text="Constraints (x1, x2 >= 0)", padding=8)
        self.box.pack(fill="x", pady=8)
        for row in [("1", "0", "<=", "4"), ("0", "2", "<=", "12"), ("3", "2", "<=", "18")]:
            self.add_row(*row)

        buttons = ttk.Frame(left)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Add constraint", command=self.add_row).pack(side="left")
        ttk.Button(buttons, text="Remove last", command=self.remove_row).pack(side="left", padx=4)
        ttk.Button(buttons, text="Solve", command=self.run).pack(side="right")

        self.output = tk.Text(left, width=48, font=("Courier", 10))
        self.output.pack(fill="both", expand=True, pady=8)

        right = ttk.Frame(self)
        right.pack(side="right", fill="both", expand=True)
        figure = Figure(figsize=(6, 6), tight_layout=True)
        self.ax = figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(figure, master=right)
        NavigationToolbar2Tk(self.canvas, right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.run()

    def _entry(self, parent, value, row, column):
        e = ttk.Entry(parent, width=6)
        e.insert(0, value)
        e.grid(row=row, column=column, padx=2, pady=2)
        return e

    def add_row(self, a="", b="", sign="<=", rhs=""):
        r = len(self.rows)
        ea = self._entry(self.box, a, r, 0)
        l1 = ttk.Label(self.box, text="x1 + ")
        l1.grid(row=r, column=1)
        eb = self._entry(self.box, b, r, 2)
        l2 = ttk.Label(self.box, text="x2 ")
        l2.grid(row=r, column=3)
        cb = ttk.Combobox(self.box, values=["<=", ">=", "="], width=4, state="readonly")
        cb.set(sign)
        cb.grid(row=r, column=4)
        er = self._entry(self.box, rhs, r, 5)
        self.rows.append((ea, eb, cb, er, l1, l2))

    def remove_row(self):
        if len(self.rows) > 1:
            for widget in self.rows.pop():
                widget.destroy()

    def run(self):
        try:
            c1, c2 = float(self.c1.get()), float(self.c2.get())
            cons = [Constraint(float(a.get()), float(b.get()), s.get(), float(r.get()))
                    for a, b, s, r, *_ in self.rows]
            maximize = self.kind.get() == "Maximize"
            result = solve(c1, c2, cons, maximize)
        except ValueError as error:
            messagebox.showerror("Input error", f"Please check your numbers.\n{error}")
            return
        self.output.delete("1.0", "end")
        self.output.insert("end", format_report(c1, c2, cons, maximize, result))
        draw(self.ax, c1, c2, cons, result)
        self.canvas.draw()


if __name__ == "__main__":
    App().mainloop()
