"""Graphical method solver for two-variable Linear Programming problems."""
from dataclasses import dataclass, field
from itertools import combinations
import math

TOL = 1e-7


@dataclass
class Constraint:
    a: float          # coefficient of x1
    b: float          # coefficient of x2
    sign: str         # "<=", ">=" or "="
    rhs: float

    def satisfied(self, x, y):
        value = self.a * x + self.b * y
        slack = TOL * max(1.0, abs(self.rhs), abs(self.a * x), abs(self.b * y))
        if self.sign == "<=":
            return value <= self.rhs + slack
        if self.sign == ">=":
            return value >= self.rhs - slack
        return abs(value - self.rhs) <= slack


@dataclass
class Result:
    status: str                       # optimal | multiple | unbounded | infeasible
    vertices: list = field(default_factory=list)   # [(x1, x2, z)]
    optimal: list = field(default_factory=list)    # [(x1, x2)]
    z: float = None


def _intersection(l1, l2):
    """Intersection of lines a*x + b*y = c (Cramer's rule)."""
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-12:
        return None
    return ((c1 * b2 - c2 * b1) / det, (a1 * c2 - a2 * c1) / det)


def solve(c1, c2, constraints, maximize=True):
    """Solve max/min Z = c1*x1 + c2*x2 with x1, x2 >= 0."""
    for con in constraints:
        if con.sign not in ("<=", ">=", "="):
            raise ValueError(f"Unknown sign: {con.sign}")
        if abs(con.a) < TOL and abs(con.b) < TOL:
            raise ValueError("A constraint cannot have both coefficients equal to 0.")

    lines = [(k.a, k.b, k.rhs) for k in constraints] + [(1, 0, 0), (0, 1, 0)]

    def feasible(x, y):
        return x >= -TOL and y >= -TOL and all(k.satisfied(x, y) for k in constraints)

    # 1) corner points = feasible intersections of boundary lines
    points = []
    for l1, l2 in combinations(lines, 2):
        p = _intersection(l1, l2)
        if p and feasible(*p):
            p = tuple(0.0 if abs(v) < TOL else v for v in p)
            if not any(math.dist(p, q) < 1e-6 for q in points):
                points.append(p)

    # With x1, x2 >= 0 a non-empty region always has at least one corner point
    if not points:
        return Result("infeasible")

    def z_of(p):
        return c1 * p[0] + c2 * p[1]

    vertices = [(x, y, z_of((x, y))) for x, y in sorted(points)]

    # 2) unboundedness: is there a feasible direction that keeps improving Z?
    sense = 1 if maximize else -1
    directions = [(1, 0), (0, 1)]
    for k in constraints:
        directions += [(k.b, -k.a), (-k.b, k.a)]
    for dx, dy in directions:
        norm = math.hypot(dx, dy)
        dx, dy = dx / norm, dy / norm
        if dx < -TOL or dy < -TOL:
            continue
        ok = True
        for k in constraints:
            move = k.a * dx + k.b * dy
            if (k.sign == "<=" and move > TOL) or \
               (k.sign == ">=" and move < -TOL) or \
               (k.sign == "=" and abs(move) > TOL):
                ok = False
                break
        if ok and sense * (c1 * dx + c2 * dy) > TOL:
            return Result("unbounded", vertices)

    # 3) the best corner point is optimal
    best = max(vertices, key=lambda v: sense * v[2])[2]
    optimal = [(x, y) for x, y, z in vertices
               if abs(z - best) <= TOL * max(1.0, abs(best))]

    status = "optimal"
    if len(optimal) > 1:
        status = "multiple"
    else:
        # an unbounded edge parallel to the objective also gives many optima
        x0, y0 = optimal[0]
        for dx, dy in directions:
            norm = math.hypot(dx, dy)
            dx, dy = dx / norm, dy / norm
            if abs(c1 * dx + c2 * dy) <= TOL and feasible(x0 + dx, y0 + dy):
                status = "multiple"
                break
    return Result(status, vertices, optimal, best)


def format_report(c1, c2, constraints, maximize, result):
    out = [f"{'Maximize' if maximize else 'Minimize'} Z = {c1:g}x1 + {c2:g}x2",
           "Subject to:"]
    out += [f"  {k.a:g}x1 + {k.b:g}x2 {k.sign} {k.rhs:g}" for k in constraints]
    out += ["  x1, x2 >= 0", ""]
    if result.status == "infeasible":
        out.append("Infeasible: no point satisfies all constraints.")
        return "\n".join(out)
    out.append("Corner points:")
    out += [f"  ({x:.4g}, {y:.4g})  ->  Z = {z:.4g}" for x, y, z in result.vertices]
    out.append("")
    if result.status == "unbounded":
        out.append("Unbounded: Z can be improved without limit.")
    else:
        x, y = result.optimal[0]
        out.append(f"Optimal solution: x1 = {x:.4g}, x2 = {y:.4g}, Z = {result.z:.4g}")
        if result.status == "multiple":
            pts = ", ".join(f"({a:.4g}, {b:.4g})" for a, b in result.optimal)
            out.append(f"Multiple optimal solutions exist. Optimal corner(s): {pts}")
    return "\n".join(out)


if __name__ == "__main__":
    cons = [Constraint(1, 0, "<=", 4),
            Constraint(0, 2, "<=", 12),
            Constraint(3, 2, "<=", 18)]
    res = solve(3, 5, cons, maximize=True)
    print(format_report(3, 5, cons, True, res))
