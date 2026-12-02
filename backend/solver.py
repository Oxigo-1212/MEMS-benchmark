"""Root-finding methods for the 1D MEMS equilibrium equation."""

import math
from dataclasses import dataclass, field

from errors import UnsupportedMethodError
from models import (
    BenchmarkCase,
    ConvergenceStatus,
    IterationRecord,
    MethodName,
    SolverResult,
    StopCriterion,
)

PULL_IN_ALPHA: float = 4.0 / 27.0
MAX_ABS_DISPLACEMENT = 1e12
MIN_ABS_DENOMINATOR = 1e-15

_STATUS_MESSAGES = {
    ConvergenceStatus.CONVERGED: "Convergence criterion met.",
    ConvergenceStatus.DIVERGED: "Displacement is non-finite or exceeds 1e12 in magnitude.",
    ConvergenceStatus.INVALID_BRACKET: "Bracket endpoints have residuals of the same sign.",
    ConvergenceStatus.MAX_ITERATIONS: "Iteration limit reached before convergence.",
    ConvergenceStatus.ZERO_DERIVATIVE: "Derivative or denominator is at most 1e-15 in magnitude.",
}


def force_residual(u: float, r: float) -> float:
    return u * ((1.0 - u) ** 2) - r * PULL_IN_ALPHA


def force_derivative(u: float) -> float:
    return (1.0 - u) * (1.0 - 3.0 * u)


@dataclass(slots=True)
class _Run:
    case: BenchmarkCase
    history: list[IterationRecord] = field(default_factory=list)
    function_evals: int = 0
    derivative_evals: int = 0

    def residual(self, u: float) -> float:
        self.function_evals += 1
        return force_residual(u, self.case.r)

    def derivative(self, u: float) -> float:
        self.derivative_evals += 1
        return force_derivative(u)

    def record(self, u: float, residual: float, step_size: float) -> bool:
        self.history.append(IterationRecord(len(self.history) + 1, u, residual, step_size))
        if residual == 0.0:
            return True
        step_ok = step_size <= self.case.tol
        residual_ok = abs(residual) <= self.case.tol
        match self.case.stop_criterion:
            case StopCriterion.STEP:
                return step_ok
            case StopCriterion.RESIDUAL:
                return residual_ok
            case StopCriterion.BOTH:
                return step_ok and residual_ok

    def result(
        self,
        status: ConvergenceStatus,
        *,
        estimate: tuple[float, float] | None = None,
        message: str | None = None,
    ) -> SolverResult:
        if estimate is None and self.history:
            last = self.history[-1]
            estimate = (last.u, last.residual)
        root, residual = estimate if estimate is not None else (None, None)
        return SolverResult(
            case_id=self.case.case_id,
            method=self.case.method,
            status=status,
            root=root,
            residual=residual,
            iterations=len(self.history),
            function_evals=self.function_evals,
            derivative_evals=self.derivative_evals,
            history=tuple(self.history),
            message=message if message is not None else _STATUS_MESSAGES[status],
        )


def _unsafe(u: float) -> bool:
    return not math.isfinite(u) or abs(u) > MAX_ABS_DISPLACEMENT


def _opposite_sign(fa: float, fb: float) -> bool:
    return (fa < 0.0) != (fb < 0.0)


def _initial_bracket(run: _Run) -> tuple[float, float, float, float] | SolverResult:
    a, b = run.case.bracket_a, run.case.bracket_b
    assert a is not None and b is not None
    if _unsafe(a) or _unsafe(b):
        return run.result(ConvergenceStatus.DIVERGED)
    if a >= b:
        return run.result(
            ConvergenceStatus.INVALID_BRACKET,
            message="The lower bracket endpoint must be less than the upper endpoint.",
        )
    fa, fb = run.residual(a), run.residual(b)
    if fa == 0.0:
        return run.result(ConvergenceStatus.CONVERGED, estimate=(a, fa))
    if fb == 0.0:
        return run.result(ConvergenceStatus.CONVERGED, estimate=(b, fb))
    if not _opposite_sign(fa, fb):
        return run.result(ConvergenceStatus.INVALID_BRACKET)
    return a, b, fa, fb


def _solve_bisection(run: _Run) -> SolverResult:
    bracket = _initial_bracket(run)
    if isinstance(bracket, SolverResult):
        return bracket
    a, b, fa, _ = bracket
    for _ in range(run.case.max_iter):
        c = 0.5 * (a + b)
        if _unsafe(c):
            return run.result(ConvergenceStatus.DIVERGED)
        fc = run.residual(c)
        if run.record(c, fc, abs(b - a)):
            return run.result(ConvergenceStatus.CONVERGED)
        if _opposite_sign(fa, fc):
            b = c
        else:
            a, fa = c, fc
    return run.result(ConvergenceStatus.MAX_ITERATIONS)


def _solve_newton(run: _Run) -> SolverResult:
    u = run.case.u0
    assert u is not None
    if _unsafe(u):
        return run.result(ConvergenceStatus.DIVERGED)
    fu = run.residual(u)
    if fu == 0.0:
        return run.result(ConvergenceStatus.CONVERGED, estimate=(u, fu))
    for _ in range(run.case.max_iter):
        derivative = run.derivative(u)
        if abs(derivative) <= MIN_ABS_DENOMINATOR:
            return run.result(ConvergenceStatus.ZERO_DERIVATIVE, estimate=(u, fu))
        next_u = u - fu / derivative
        if _unsafe(next_u):
            return run.result(ConvergenceStatus.DIVERGED, estimate=(u, fu))
        next_f = run.residual(next_u)
        if run.record(next_u, next_f, abs(next_u - u)):
            return run.result(ConvergenceStatus.CONVERGED)
        u, fu = next_u, next_f
    return run.result(ConvergenceStatus.MAX_ITERATIONS)


def _solve_secant(run: _Run) -> SolverResult:
    previous, current = run.case.u0, run.case.u1
    assert previous is not None and current is not None
    if _unsafe(previous) or _unsafe(current):
        return run.result(ConvergenceStatus.DIVERGED)
    previous_f, current_f = run.residual(previous), run.residual(current)
    if current_f == 0.0:
        return run.result(ConvergenceStatus.CONVERGED, estimate=(current, current_f))
    for _ in range(run.case.max_iter):
        denom = current_f - previous_f
        if abs(denom) <= MIN_ABS_DENOMINATOR:
            return run.result(ConvergenceStatus.ZERO_DERIVATIVE, estimate=(current, current_f))
        next_u = current - current_f * (current - previous) / denom
        if _unsafe(next_u):
            return run.result(ConvergenceStatus.DIVERGED, estimate=(current, current_f))
        next_f = run.residual(next_u)
        if run.record(next_u, next_f, abs(next_u - current)):
            return run.result(ConvergenceStatus.CONVERGED)
        previous, previous_f = current, current_f
        current, current_f = next_u, next_f
    return run.result(ConvergenceStatus.MAX_ITERATIONS)


def _solve_false_position(run: _Run) -> SolverResult:
    bracket = _initial_bracket(run)
    if isinstance(bracket, SolverResult):
        return bracket
    a, b, fa, fb = bracket
    fixed = run.case.method == MethodName.SECANT_FIXED
    for iteration in range(1, run.case.max_iter + 1):
        denom = fb - fa
        if abs(denom) <= MIN_ABS_DENOMINATOR:
            return run.result(ConvergenceStatus.ZERO_DERIVATIVE)
        p = b - fb * (b - a) / denom
        if _unsafe(p):
            return run.result(ConvergenceStatus.DIVERGED)
        fp = run.residual(p)
        step_size = abs(p - b) if fixed and iteration > 1 else abs(b - a)
        if run.record(p, fp, step_size):
            return run.result(ConvergenceStatus.CONVERGED)
        if fixed:
            # After the first intercept, a is the fixed anchor and b moves.
            if iteration == 1 and not _opposite_sign(fa, fp):
                a, fa = b, fb
            b, fb = p, fp
        elif _opposite_sign(fa, fp):
            b, fb = p, fp
        else:
            a, fa = p, fp
    return run.result(ConvergenceStatus.MAX_ITERATIONS)


_SOLVERS = {
    MethodName.BISECTION: _solve_bisection,
    MethodName.NEWTON: _solve_newton,
    MethodName.SECANT: _solve_secant,
    MethodName.SECANT_SWAP: _solve_false_position,
    MethodName.SECANT_FIXED: _solve_false_position,
}


def solve_case(case: BenchmarkCase) -> SolverResult:
    """Run the configured numerical method on a validated benchmark case."""
    try:
        solver = _SOLVERS[case.method]
    except KeyError:
        raise UnsupportedMethodError(f"Unsupported solver method: {case.method!r}.") from None
    return solver(_Run(case))
