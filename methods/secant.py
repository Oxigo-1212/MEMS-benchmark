"""Secant method generator (yields (u, f(u), step) each iteration)."""

import math
from collections.abc import Callable, Generator


def secant(
    initial: float | tuple[float, float],
    f: Callable[[float], float],
    _df: Callable[[float], float],
) -> Generator[tuple[float, float, float | None], None, str]:
    if not isinstance(initial, tuple) or not (math.isfinite(initial[0]) and math.isfinite(initial[1])):
        return "nonfinite"
    u0, u1 = initial
    f0, f1 = f(u0), f(u1)
    yield u1, f1, None

    while True:
        denom = f1 - f0
        if not math.isfinite(denom):
            return "nonfinite"
        if denom == 0.0:
            return "zero_denominator"
        u_next = u1 - f1 * (u1 - u0) / denom
        if not math.isfinite(u_next):
            return "nonfinite"
        f_next = f(u_next)
        yield u_next, f_next, abs(u_next - u1)
        u0, f0 = u1, f1
        u1, f1 = u_next, f_next
