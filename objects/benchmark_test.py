"""Data type for a parsed benchmark test case."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BenchmarkTest:
    name: str
    method: str
    r: float
    initial: float | tuple[float, float]
    tol: float = 1e-10
    max_iter: int = 100
    stop: str = "step"
