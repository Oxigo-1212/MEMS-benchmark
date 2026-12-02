# MEMS-benchmark Backend Specification

- **Purpose:** Specify the 1D MEMS target equation, five root-finding algorithms, stopping criteria, and failure reporting for the numerical backend.
- **For:** Backend engineers implementing `backend/`.
- **Version:** 0.1.0 (2026-11-29)
- **Instead of this:** Read [the shared interface contract](contract.md) for shared types and error classes, or read [the frontend specification](frontend.md) for `.txt` configuration parsing.

## Contents

- [1. Summary](#1-summary)
- [2. Interface and Data Flow](#2-interface-and-data-flow)
- [3. Target Equation and Derivative](#3-target-equation-and-derivative)
- [4. Shared Stopping Criteria and Failure Guards](#4-shared-stopping-criteria-and-failure-guards)
- [5. Numerical Method Specifications](#5-numerical-method-specifications)

## 1. Summary

The backend executes root-finding solvers on the 1D Micro-Electro-Mechanical Systems (MEMS) equilibrium equation and returns a `SolverResult` defined in [the shared interface contract](contract.md) containing the estimated root, residual, evaluation counts, and failure status. It uses only the Python 3.14 standard library (`math`) and does not parse `.txt` files.

The backend engineer owns `backend/` and must expose `solve_case(case: BenchmarkCase) -> SolverResult` from `backend/__init__.py`. Every numerical failure must return a `SolverResult` with the appropriate `ConvergenceStatus` and `message`.

## 2. Interface and Data Flow

```mermaid
flowchart LR
    Case["BenchmarkCase"] --> Solve["solve_case"]
    Solve --> Solver["Method solver (5 methods)"]
    Solver --> Model["f(u) & f'(u)"]
    Solver --> Result["SolverResult"]
```

The diagram shows how `solve_case` processes a `BenchmarkCase`. It selects one of the five numerical methods, evaluates $f(u)$ and (for Newton) $f'(u)$ while logging each iteration, and returns a frozen `SolverResult` with the convergence status, estimated solution, and error report.

## 3. Target Equation and Derivative

Define the pull-in scaling constant:

```python
PULL_IN_ALPHA: float = 4.0 / 27.0
```

Implement two pure functions:

- **`force_residual(u: float, r: float) -> float`:** Returns `u * ((1.0 - u) ** 2) - r * PULL_IN_ALPHA`.
- **`force_derivative(u: float) -> float`:** Returns `(1.0 - u) * (1.0 - 3.0 * u)`.

Track `function_evals` and `derivative_evals` inside each solver by incrementing counters on every call to `force_residual` and `force_derivative`.

## 4. Shared Stopping Criteria and Failure Guards

All five solvers share the same stopping rules and numerical safety guards.

### 4.1. Stopping criteria

At iteration $k \ge 1$, given current residual $r_k = f(u_k)$ and `step_size`:

- **`StopCriterion.STEP`:** Stop with `CONVERGED` when `step_size is not None and step_size <= case.tol`.
- **`StopCriterion.RESIDUAL`:** Stop with `CONVERGED` when `abs(r_k) <= case.tol`.
- **`StopCriterion.BOTH`:** Stop with `CONVERGED` when `step_size is not None and step_size <= case.tol and abs(r_k) <= case.tol`.
- **Exact root shortcut:** If `r_k == 0.0`, stop immediately with `CONVERGED` regardless of `stop_criterion`, because further secant or bracketed updates would divide by zero or stall.

### 4.2. Failure guards

Check these conditions in this order on every iteration:

1. **Non-finite or overflow:** If `not math.isfinite(u_k)` or `abs(u_k) > 1e12`, stop with `ConvergenceStatus.DIVERGED`. Apply the same check to initial guesses and endpoints before evaluating them.
2. **Zero derivative or denominator:** If `abs(denom) <= 1e-15` in Newton or any secant update, stop with `ConvergenceStatus.ZERO_DERIVATIVE`.
3. **Iteration limit:** If the loop finishes `case.max_iter` iterations without converging, stop with `ConvergenceStatus.MAX_ITERATIONS`.

## 5. Numerical Method Specifications

Every method appends one `IterationRecord(k, u_k, residual_k, step_size)` per completed iteration.

### 5.1. Bisection (`bisection`)

- **Pre-loop check:** Require `a < b`. Evaluate `fa = f(a)` and `fb = f(b)` (counts as 2 `function_evals`). If `fa == 0.0`, return `CONVERGED` at `a` (`iterations = 0`). If `fb == 0.0`, return `CONVERGED` at `b` (`iterations = 0`). If the residuals have the same sign, return `INVALID_BRACKET` (`iterations = 0`). Compare signs directly to avoid underflow when residuals are small.
- **Iteration $k$:** Set `c = 0.5 * (a + b)`, evaluate `fc = f(c)`, and set `step_size = abs(b - a)`. Record `IterationRecord(k, c, fc, step_size)`. Check stopping criteria.
- **Bracket update:** If `fa` and `fc` have opposite signs, set `b = c` and `fb = fc`. Otherwise set `a = c` and `fa = fc`.

### 5.2. Newton-Raphson (`newton`)

- **Initialization:** Set `u = case.u0` and evaluate `fu = f(u)`. If `fu == 0.0`, return `CONVERGED` at `u` with zero iterations and zero derivative evaluations.
- **Iteration $k$:** Evaluate `dfu = f'(u)`. If `abs(dfu) <= 1e-15`, return `ZERO_DERIVATIVE` with `root = u`. Compute `u_next = u - fu / dfu` and `step_size = abs(u_next - u)`. Guard `u_next` for divergence, then evaluate `f_next = f(u_next)`. Record `IterationRecord(k, u_next, f_next, step_size)`. Check stopping criteria, then set `u = u_next` and reuse `f_next` as `fu`.

### 5.3. Standard Secant (`secant`)

- **Initialization:** Set `u_prev = case.u0` and `u_curr = case.u1`. Evaluate `f_prev = f(u_prev)` and `f_curr = f(u_curr)` (2 `function_evals`). If `f_curr == 0.0`, return `CONVERGED` at `u_curr` (`iterations = 0`).
- **Iteration $k$:** Set `denom = f_curr - f_prev`. If `abs(denom) <= 1e-15`, return `ZERO_DERIVATIVE` with `root = u_curr`. Compute:

```python
u_next = u_curr - f_curr * (u_curr - u_prev) / denom
```

Guard `u_next` for divergence. Evaluate `f_next = f(u_next)` and set `step_size = abs(u_next - u_curr)`. Record `IterationRecord(k, u_next, f_next, step_size)`. Check stopping criteria, then shift `(u_prev, f_prev) = (u_curr, f_curr)` and `(u_curr, f_curr) = (u_next, f_next)`.

### 5.4. Swapping Secant / False Position (`secant_swap`)

This bracketed secant variation computes the secant intercept $p$ between the two bracket endpoints and swaps $p$ into whichever endpoint has the same residual sign, preserving $f(a) \cdot f(b) < 0$.

- **Pre-loop check:** Run the same bracket check as `bisection` (Section 5.1) on `(a, b)` to get `fa = f(a)` and `fb = f(b)`.
- **Iteration $k$:**
  1. Compute `denom = fb - fa`. If `abs(denom) <= 1e-15`, return `ZERO_DERIVATIVE`.
  2. Compute `p = b - fb * (b - a) / denom`.
  3. Guard `p` for divergence, then evaluate `fp = f(p)`.
  4. Set `step_size = abs(b - a)` (matching [the shared interface contract](contract.md)). Record `IterationRecord(k, p, fp, step_size)` and check stopping criteria.
  5. **Endpoint swap:** If `fa` and `fp` have opposite signs, set `b = p` and `fb = fp`. Otherwise set `a = p` and `fa = fp`.

### 5.5. Fixed-Endpoint Secant (`secant_fixed`)

This bracketed secant variation runs on `[a, b]` without requiring $f''(u)$, keeps one endpoint $d \in \{a, b\}$ fixed after setup, and iterates with the fixed-anchor secant update `u_next = u - fu * (u - d) / (fu - fd)`.

- **Pre-loop check:** Run the same bracket check as `bisection` (Section 5.1) on `(a, b)` to get `fa = f(a)` and `fb = f(b)`.
- **First iteration:** Compute the same chord intercept as `secant_swap`. Record it with `step_size = abs(b - a)` and check the stopping criteria. If continuing, choose the endpoint whose residual has the opposite sign to the intercept residual as the fixed anchor `(d, fd)`. Start the moving estimate at the intercept.
- **Subsequent iterations:** Compute `u_next = u - fu * (u - d) / (fu - fd)`, guarding the denominator and the new estimate. Record `step_size = abs(u_next - u)` and check the stopping criteria. Keep `(d, fd)` fixed even if the moving residual changes sign.
