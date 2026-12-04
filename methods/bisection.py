"""Bisection method generator (yields (u, f(u), half_width) each iteration)."""

import math
from collections.abc import Callable, Generator


def bisection(
    initial: float | tuple[float, float],
    f: Callable[[float], float],
    _df: Callable[[float], float],
) -> Generator[tuple[float, float, float | None], None, str]:
    if not isinstance(initial, tuple):
        return "no_bracket"
    a, b = initial
    if not (math.isfinite(a) and math.isfinite(b)):
        return "nonfinite"
    if a >= b:
        return "no_bracket"

    fa, fb = f(a), f(b)
    if fa == 0.0:
        yield a, fa, None
    if fb == 0.0:
        yield b, fb, None
    if (fa < 0.0) == (fb < 0.0):
        return "no_bracket"

    while True:
        c = a + (b - a) / 2.0
        fc = f(c)
        yield c, fc, (b - a) / 2.0
        if (fa < 0.0) == (fc < 0.0):
            a, fa = c, fc
        else:
            b = c
