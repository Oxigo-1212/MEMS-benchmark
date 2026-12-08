"""Newton's method generator (yields (u, f(u), step) each iteration)."""

import math
from collections.abc import Callable, Generator

MIN_DENOM = 1e-15


def newton(
    initial: float | tuple[float, float],
    f: Callable[[float], float],
    df: Callable[[float], float],
) -> Generator[tuple[float, float, float | None], None, str]:
    if isinstance(initial, bool) or not isinstance(initial, (int, float)) or not math.isfinite(initial):
        return "nonfinite"
    u = float(initial)
    fu = f(u)
    if not math.isfinite(fu):
        return "nonfinite"
    yield u, fu, None

    while True:
        dfu = df(u)
        if not math.isfinite(dfu):
            return "nonfinite"
        if abs(dfu) <= MIN_DENOM:
            return "zero_derivative"
        u_next = u - fu / dfu
        if not math.isfinite(u_next):
            return "nonfinite"
        f_next = f(u_next)
        if not math.isfinite(f_next):
            return "nonfinite"
        yield u_next, f_next, abs(u_next - u)
        u, fu = u_next, f_next
