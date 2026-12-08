"""Bisection method generator (yields (u, f(u), half_width) each iteration)."""

import math
from collections.abc import Callable, Generator


def bisection(
    initial: float | tuple[float, float],
    f: Callable[[float], float],
    _df: Callable[[float], float],
) -> Generator[tuple[float, float, float | None], None, str]:
    if not isinstance(initial, tuple) or len(initial) != 2:
        return "no_bracket"
    raw_a, raw_b = initial
    if (
        isinstance(raw_a, bool)
        or isinstance(raw_b, bool)
        or not isinstance(raw_a, (int, float))
        or not isinstance(raw_b, (int, float))
    ):
        return "nonfinite"
    a, b = float(raw_a), float(raw_b)
    if not (math.isfinite(a) and math.isfinite(b)):
        return "nonfinite"
    if a >= b:
        return "no_bracket"

    fa, fb = f(a), f(b)
    if not (math.isfinite(fa) and math.isfinite(fb)):
        return "nonfinite"
    if fa == 0.0:
        yield a, fa, None
        return "converged"
    if fb == 0.0:
        yield b, fb, None
        return "converged"
    if (fa < 0.0) == (fb < 0.0):
        return "no_bracket"

    while True:
        c = a + (b - a) / 2.0
        fc = f(c)
        if not math.isfinite(fc):
            return "nonfinite"
        yield c, fc, (b - a) / 2.0
        if (fa < 0.0) == (fc < 0.0):
            a, fa = c, fc
        else:
            b = c
