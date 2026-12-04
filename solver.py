"""Single wrapper that drives every method generator, tracks evals, logs iterations, and builds Result."""

import math

from methods import bisection, newton, secant
from objects import BenchmarkTest, Problem, Result

METHODS = {"bisection": bisection, "newton": newton, "secant": secant}


def run_test(test: BenchmarkTest, *, verbose: bool = False) -> Result:
    """Wrap one method generator: count evals, check (R)/(S) stopping, optionally print each iteration."""
    method_fn = METHODS.get(test.method)
    if method_fn is None:
        raise ValueError(f"Unsupported method: {test.method!r}")

    problem = Problem(test.r)
    f_evals = 0
    df_evals = 0

    def eval_f(u: float) -> float:
        nonlocal f_evals
        f_evals += 1
        return problem.residual(u)

    def eval_df(u: float) -> float:
        nonlocal df_evals
        df_evals += 1
        return problem.derivative(u)

    gen = method_fn(test.initial, eval_f, eval_df)
    history: list[float] = []
    u: float | None = None
    fu: float | None = None
    iterations = 0
    status = "max_iter"

    while iterations < test.max_iter:
        try:
            u_next, f_next, step = next(gen)
        except StopIteration as stop:
            status = stop.value or "max_iter"
            break

        if not math.isfinite(u_next):
            status = "nonfinite"
            break

        u, fu = u_next, f_next
        history.append(u)
        if step is not None:
            iterations += 1
            if verbose:
                print(f"  [{test.name}] iter {iterations:3d}: u={u:.12g}  f(u)={fu:.3e}  step={step:.3e}")

        converged = (
            fu == 0.0
            or (test.stop == "residual" and abs(fu) <= test.tol)
            or (test.stop == "step" and step is not None and step <= test.tol)
        )
        if converged:
            status = "converged"
            break

    return Result(
        name=test.name,
        method=test.method,
        status=status,
        root=u,
        residual=fu,
        iterations=iterations,
        f_evals=f_evals,
        df_evals=df_evals,
        history=tuple(history),
        message=status,
        true_root=problem.solve(),
        abs_error=problem.true_error(u),
        branch=problem.classify_branch(u, status),
        post_check=problem.post_check(u),
    )


def solve_all(tests: list[BenchmarkTest], *, verbose: bool = False) -> list[Result]:
    """Run all benchmark tests through run_test."""
    return [run_test(test, verbose=verbose) for test in tests]
