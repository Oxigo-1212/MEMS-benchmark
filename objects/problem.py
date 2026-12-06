"""1D MEMS parallel-plate actuator equilibrium equation and 50-digit reference roots."""

import math
from dataclasses import dataclass

from mpmath import mp

PULL_IN_ALPHA = 4.0 / 27.0


@dataclass(frozen=True, slots=True)
class Problem:
    """Normalized force-balance equation f(u) = u * (1 - u)^2 - (4/27) * r."""

    r: float

    @property
    def alpha(self) -> float:
        return self.r * PULL_IN_ALPHA

    def residual(self, u: float) -> float:
        return u * ((1.0 - u) ** 2) - self.alpha

    def derivative(self, u: float) -> float:
        return (1.0 - u) * (1.0 - 3.0 * u)

    def reference_roots(self) -> dict[str, mp.mpf | None]:
        """Compute 50-digit reference roots for the exact float64 alpha used by solvers."""
        with mp.workdps(50):
            if self.r == 1.0:
                return {
                    "stable": None,
                    "unstable": None,
                    "critical": mp.mpf(1) / 3,
                    "outside": mp.mpf(4) / 3,
                }
            alpha_mp = mp.mpf(self.alpha)
            roots = mp.polyroots(
                [-alpha_mp, mp.mpf(1), mp.mpf(-2), mp.mpf(1)],
                asc=True,
                maxsteps=200,
                extraprec=30,
            )
            real_roots = sorted(mp.re(z) for z in roots if abs(mp.im(z)) < mp.mpf("1e-30"))
            if 0.0 <= self.r < 1.0 and len(real_roots) == 3:
                return {
                    "stable": real_roots[0],
                    "unstable": real_roots[1],
                    "critical": None,
                    "outside": real_roots[2],
                }
            return {
                "stable": None,
                "unstable": None,
                "critical": None,
                "outside": real_roots[-1] if real_roots else None,
            }

    def solve(self) -> float | None:
        """Return the target physical root (u_s for 0 <= r < 1, 1/3 for r = 1, else None)."""
        refs = self.reference_roots()
        target = refs["stable"] if refs["stable"] is not None else refs["critical"]
        return float(target) if target is not None else None

    def float64_left_root_at_pull_in(self) -> mp.mpf:
        """At r = 1 the float64 alpha is 4/27 - 8.2e-18, so the solvers actually face two simple
        roots 1/3 -+ 2.9e-9 instead of the double root 1/3. Errors are measured against the left one."""
        with mp.workdps(50):
            alpha_mp = mp.mpf(self.alpha)
            roots = mp.polyroots([-alpha_mp, mp.mpf(1), mp.mpf(-2), mp.mpf(1)], asc=True, maxsteps=200, extraprec=300)
            return min(mp.re(z) for z in roots if abs(mp.im(z)) < mp.mpf("1e-30") and 0 <= mp.re(z) < mp.mpf(1) / 3)

    def true_error(self, u: float | None) -> float | None:
        """Return 50-digit |u - u*| against the target root (u_s; at r = 1 the float64 left root), or None."""
        if u is None or not math.isfinite(u):
            return None
        refs = self.reference_roots()
        target = refs["stable"] if refs["stable"] is not None else refs["critical"]
        if self.r == 1.0:
            target = self.float64_left_root_at_pull_in()
        if target is None:
            return None
        with mp.workdps(50):
            return float(abs(mp.mpf(u) - target))

    def post_check(self, u: float | None) -> bool:
        """Stability check (Eq. 4): True iff u in [0, 1) and f'(u) > 0."""
        if u is None or not math.isfinite(u):
            return False
        return 0.0 <= u < 1.0 and self.derivative(u) > 0.0

    def classify_branch(self, u: float | None, status: str) -> str:
        """Classify a solver output into stable, unstable, critical, outside_domain, or unresolved."""
        if u is None or not math.isfinite(u):
            return "unresolved"
        if not (0.0 <= u < 1.0):
            return "outside_domain"
        if status != "converged":
            return "unresolved"
        if self.r == 1.0:
            return "critical"
        refs = self.reference_roots()
        u_s, u_u = refs["stable"], refs["unstable"]
        if u_s is None or u_u is None:
            return "unresolved"
        with mp.workdps(50):
            u_mp = mp.mpf(u)
            return "stable" if abs(u_mp - u_s) <= abs(u_mp - u_u) else "unstable"
