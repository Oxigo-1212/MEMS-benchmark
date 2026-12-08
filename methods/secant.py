"""Secant method generator (yields (u, f(u), step) each iteration)."""

import math
from collections.abc import Callable, Generator


def secant(
    initial: float | tuple[float, float],
    f: Callable[[float], float],
    _df: Callable[[float], float],
) -> Generator[tuple[float, float, float | None], None, str]:
    if not isinstance(initial, tuple) or len(initial) != 2:
        return "nonfinite"
    raw_u0, raw_u1 = initial
    if (
        isinstance(raw_u0, bool)
        or isinstance(raw_u1, bool)
        or not isinstance(raw_u0, (int, float))
        or not isinstance(raw_u1, (int, float))
    ):
        return "nonfinite"
    u0, u1 = float(raw_u0), float(raw_u1)
    if not (math.isfinite(u0) and math.isfinite(u1)):
        return "nonfinite"
    f0, f1 = f(u0), f(u1)
    if not (math.isfinite(f0) and math.isfinite(f1)):
        return "nonfinite"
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
        if not math.isfinite(f_next):
            return "nonfinite"
        yield u_next, f_next, abs(u_next - u1)
        u0, f0 = u1, f1
        u1, f1 = u_next, f_next
