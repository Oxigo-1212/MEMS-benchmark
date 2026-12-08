"""Minimal INI parser for 1D MEMS benchmark tests."""

import configparser
import math
from pathlib import Path

from objects import BenchmarkTest

METHOD_ARITY = {"bisection": 2, "newton": 1, "secant": 2}
METHODS = set(METHOD_ARITY)
STOP_MODES = {"step", "residual"}


def parse_tests(path: str | Path) -> list[BenchmarkTest]:
    """Read an INI .txt file and return an ordered list of BenchmarkTest."""
    config = configparser.ConfigParser(inline_comment_prefixes=("#",), interpolation=None)
    with Path(path).open(encoding="utf-8") as fh:
        config.read_file(fh)

    tests: list[BenchmarkTest] = []
    for name in config.sections():
        section = config[name]
        method = section["method"].strip()
        if method not in METHODS:
            raise ValueError(f"[{name}] unknown method: {method!r}")
        stop = section.get("stop", "step").strip()
        if stop not in STOP_MODES:
            raise ValueError(f"[{name}] stop must be 'step' or 'residual'; got {stop!r}")

        r = float(section["r"])
        if not math.isfinite(r):
            raise ValueError(f"[{name}] r must be finite")
        tol = float(section.get("tol", "1e-10"))
        if not math.isfinite(tol) or tol < 0.0:
            raise ValueError(f"[{name}] tol must be a non-negative finite number")
        max_iter = int(section.get("max_iter", "100"))
        if max_iter <= 0:
            raise ValueError(f"[{name}] max_iter must be > 0; got {max_iter}")

        tests.append(
            BenchmarkTest(
                name=name,
                method=method,
                r=r,
                initial=_parse_initial(section["initial"], name, method),
                tol=tol,
                max_iter=max_iter,
                stop=stop,
            )
        )
    return tests


def _parse_initial(raw: str, name: str, method: str) -> float | tuple[float, float]:
    values = [float(part.strip()) for part in raw.split(",") if part.strip()]
    expected = METHOD_ARITY[method]
    if len(values) != expected:
        raise ValueError(f"[{name}] method '{method}' requires {expected} initial value(s); got {len(values)}")
    return values[0] if expected == 1 else (values[0], values[1])
