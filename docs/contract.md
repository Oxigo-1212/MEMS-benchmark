# MEMS-benchmark Shared Interface Contract

- **Purpose:** Define the shared data types, mathematical model, and error contract that connect the configuration frontend to the numerical solver backend.
- **For:** Frontend engineers, backend engineers, and integration reviewers working on `benchmark`.
- **Version:** 0.1.0 (2026-11-29)
- **Instead of this:** Read [the frontend specification](frontend.md) to implement the `.txt` parser, or read [the backend specification](backend.md) to implement the root-finding solvers.

## Contents

- [1. Summary](#1-summary)
- [2. System Architecture](#2-system-architecture)
- [3. Mathematical Model](#3-mathematical-model)
- [4. Data Model](#4-data-model)
- [5. Error Handling](#5-error-handling)
- [6. Module Layout and Ownership](#6-module-layout-and-ownership)

## 1. Summary

This contract separates `benchmark` into two independent subsystems: a configuration frontend and a numerical solver backend. The frontend reads a plain-text (`.txt`) dataset file and produces validated, immutable `BenchmarkCase` records. The backend consumes each `BenchmarkCase`, runs the requested root-finding method on the 1D Micro-Electro-Mechanical Systems (MEMS) force-balance equation, and returns a `SolverResult`.

Both teams must implement against the exact Python 3.14 types in Section 4. Neither team may import internal modules from the other team's package. Any change to a type, field name, enum value, or error class requires updating this file first.

## 2. System Architecture

### 2.1. Component boundaries and data flow

```mermaid
flowchart LR
    TxtFile["Plain-text dataset (.txt)"] --> Frontend["Frontend (parser & validator)"]
    Frontend -->|"BenchmarkSuite"| Runner["Benchmark Runner"]
    Runner -->|"BenchmarkCase"| Backend["Backend (solvers)"]
    Backend -->|"SolverResult"| Runner
```

The diagram shows a linear pipeline across three components. A plain-text dataset file enters the frontend, which parses and validates it into a `BenchmarkSuite`. The benchmark runner iterates over each `BenchmarkCase` in that suite and passes it to the backend. The backend runs the configured numerical method and returns a `SolverResult` to the runner.

### 2.2. Why the frontend and backend stay separate

Merging file parsing into the solver functions would couple numerical code to text formatting rules. Separating them provides three properties:

- **Independent testing:** Backend engineers can construct `BenchmarkCase` instances directly without writing `.txt` files.
- **Guaranteed preconditions:** Solvers receive only validated parameters, so numerical loops do not repeat input range checks.
- **Parallel delivery:** Frontend and backend engineers can build and merge their packages concurrently against `benchmark/models.py`.

## 3. Mathematical Model

All benchmark runs simulate the dimensionless 1D parallel-plate MEMS force-balance equation.

### 3.1. Target equation and derivative

Let $u = x / d$ denote normalized plate displacement toward the fixed electrode, where $u = 0$ is the rest position and $u = 1$ is zero gap. Let $r = \alpha / \alpha_c = (V / V_{\text{PI}})^2 > 0$ denote the dimensionless electrostatic load ratio normalized by the pull-in critical load $\alpha_c = 4 / 27$.

The polynomial equilibrium function $f(u)$ and its first derivative $f'(u)$ are:

```text
f(u)  = u * (1 - u)^2 - r * (4 / 27)
f'(u) = (1 - u) * (1 - 3 * u)
```

An equilibrium $u^*$ satisfies $f(u^*) = 0$. Because $f(u)$ is a cubic polynomial, it is defined and smooth for all real $u$ with no singularity at $u = 1$.

## 4. Data Model

All shared types live in `benchmark/models.py` and use Python 3.14 standard-library `dataclasses` and `enum`. Every dataclass must set `frozen=True` and `slots=True` so instances are immutable across the boundary.

### 4.1. Enumerations

```python
from enum import StrEnum


class MethodName(StrEnum):
    BISECTION = "bisection"
    NEWTON = "newton"
    SECANT = "secant"
    SECANT_SWAP = "secant_swap"
    SECANT_FIXED = "secant_fixed"


class StopCriterion(StrEnum):
    STEP = "step"
    RESIDUAL = "residual"
    BOTH = "both"


class ConvergenceStatus(StrEnum):
    CONVERGED = "converged"
    MAX_ITERATIONS = "max_iterations"
    DIVERGED = "diverged"
    ZERO_DERIVATIVE = "zero_derivative"
    INVALID_BRACKET = "invalid_bracket"
```

### 4.2. Input types (frontend writes, backend reads)

The table below fits an 80-column view and lists every field of `BenchmarkCase`.

| Field | Python Type | Meaning and constraint |
| :--- | :--- | :--- |
| `case_id` | `str` | Non-empty unique identifier within a suite. |
| `method` | `MethodName` | Numerical method to run. |
| `r` | `float` | Normalized electrostatic load ratio $r > 0$, finite. |
| `u0` | `float \| None` | Primary initial guess. Required for `newton` and `secant`; `None` for bracketed methods. |
| `u1` | `float \| None` | Secondary initial guess. Required for `secant`; `None` for all other methods. |
| `bracket_a` | `float \| None` | Lower bracket bound $a$. Required for bracketed methods; `None` for `newton` and `secant`. |
| `bracket_b` | `float \| None` | Upper bracket bound $b$ with $a < b$. Required for bracketed methods; `None` for `newton` and `secant`. |
| `tol` | `float` | Positive convergence tolerance $\text{tol} > 0$, finite. |
| `max_iter` | `int` | Maximum iterations, integer $\ge 1$. |
| `stop_criterion` | `StopCriterion` | Stopping rule: `step`, `residual`, or `both`. |
| `source_line` | `int` | 1-based line number where the case starts in the `.txt` file, or `0` if constructed programmatically. |

`BenchmarkSuite` wraps a parsed file:

```python
@dataclass(frozen=True, slots=True)
class BenchmarkSuite:
    source_path: str
    cases: tuple[BenchmarkCase, ...]
```

### 4.3. Output types (backend writes, runner reads)

Each solver records one `IterationRecord` per iteration so callers can inspect residual and step-size decay.

```python
@dataclass(frozen=True, slots=True)
class IterationRecord:
    iteration: int
    u: float
    residual: float
    step_size: float | None
```

- **`iteration`:** 1-based iteration index (`1` to `max_iter`).
- **`u`:** Displacement estimate produced at this iteration.
- **`residual`:** Value of $f(u)$ at this iteration.
- **`step_size`:** $|u_k - u_{k-1}|$ for `newton`, `secant`, and `secant_fixed` (or $|b - a|$ on an initial bracket step), or current bracket width $|b_k - a_k|$ for `bisection` and `secant_swap`; `None` when not defined.

`SolverResult` is the complete return value of a backend run:

```python
@dataclass(frozen=True, slots=True)
class SolverResult:
    case_id: str
    method: MethodName
    status: ConvergenceStatus
    root: float | None
    residual: float | None
    iterations: int
    function_evals: int
    derivative_evals: int
    history: tuple[IterationRecord, ...]
    message: str
```

- **`status`:** Exact termination outcome from `ConvergenceStatus`.
- **`root`:** Final displacement estimate, or `None` if no finite iterate was produced.
- **`residual`:** $f(\text{root})$, or `None` if `root` is `None`.
- **`iterations`:** Total iterations executed (`len(history)`).
- **`function_evals`:** Exact count of calls to $f(u)$, including initial evaluations.
- **`derivative_evals`:** Exact count of calls to $f'(u)$. Always `0` for non-Newton methods.
- **`history`:** Ordered tuple of `IterationRecord` entries from iteration 1 to `iterations`.
- **`message`:** Plain-text status or error report explaining why the solver stopped.

### 4.4. Callable signatures

The frontend exposes two public entry points in `benchmark/frontend/parser.py`:

```python
def parse_benchmark_file(path: Path) -> BenchmarkSuite: ...
def parse_benchmark_text(text: str, source_name: str = "<memory>") -> BenchmarkSuite: ...
```

The backend exposes one public entry point in `benchmark/backend/__init__.py`:

```python
def solve_case(case: BenchmarkCase) -> SolverResult: ...
```

## 5. Error Handling

Shared exceptions live in `benchmark/errors.py`.

- **`BenchmarkError(Exception)`:** Base exception for all domain errors in `benchmark`.
- **`ConfigParseError(BenchmarkError)`:** Raised by the frontend when `.txt` syntax, types, or parameter constraints fail. Must carry `source_name: str`, `line_number: int`, and `detail: str`.
- **`UnsupportedMethodError(BenchmarkError)`:** Raised by `solve_case` if an unknown `MethodName` is passed.

Numerical failures (divergence, zero derivative, invalid bracket, or hitting `max_iter`) must never raise an exception. The backend must catch or guard them and return a `SolverResult` with the matching `ConvergenceStatus` and a non-empty `message`.

## 6. Module Layout and Ownership

| Path | Owner | Responsibility |
| :--- | :--- | :--- |
| `benchmark/models.py` | Shared | Immutable dataclasses and enums defined in Section 4. |
| `benchmark/errors.py` | Shared | Shared exception classes defined in Section 5. |
| `benchmark/frontend/` | Frontend engineer | `.txt` lexer, parser, and validator. |
| `benchmark/backend/` | Backend engineer | $f(u)$ model, all 5 numerical methods, and `solve_case`. |
| `benchmark/main.py` | Integration | Command-Line Interface (CLI) wiring `parse_benchmark_file` to `solve_case` and formatting output. |
