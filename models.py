"""Shared immutable data model for MEMS-benchmark (contract.md, Section 4).

This file is shared between the frontend and the backend. Do not change a type,
field name, or enum value here without updating contract.md first.
"""

from dataclasses import dataclass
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


# --- Input types (frontend writes, backend reads) ---------------------------


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    case_id: str
    method: MethodName
    r: float
    u0: float | None
    u1: float | None
    bracket_a: float | None
    bracket_b: float | None
    tol: float
    max_iter: int
    stop_criterion: StopCriterion
    source_line: int


@dataclass(frozen=True, slots=True)
class BenchmarkSuite:
    source_path: str
    cases: tuple[BenchmarkCase, ...]


# --- Output types (backend writes, runner reads) ----------------------------


@dataclass(frozen=True, slots=True)
class IterationRecord:
    iteration: int
    u: float
    residual: float
    step_size: float | None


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