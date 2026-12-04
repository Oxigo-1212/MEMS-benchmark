"""Minimal INI parser for 1D MEMS benchmark tests."""

import configparser
from pathlib import Path

from objects import BenchmarkTest

METHODS = {"bisection", "newton", "secant"}
STOP_MODES = {"step", "residual"}


def parse_tests(path: str | Path) -> list[BenchmarkTest]:
    """Read an INI .txt file and return an ordered list of BenchmarkTest."""
    config = configparser.ConfigParser(inline_comment_prefixes=("#",), interpolation=None)
    config.read(path, encoding="utf-8")

    tests: list[BenchmarkTest] = []
    for name in config.sections():
        section = config[name]
        method = section["method"].strip()
        if method not in METHODS:
            raise ValueError(f"[{name}] unknown method: {method!r}")
        stop = section.get("stop", "step").strip()
        if stop not in STOP_MODES:
            raise ValueError(f"[{name}] stop must be 'step' or 'residual'; got {stop!r}")

        tests.append(
            BenchmarkTest(
                name=name,
                method=method,
                r=float(section["r"]),
                initial=_parse_initial(section["initial"], name),
                tol=float(section.get("tol", "1e-10")),
                max_iter=int(section.get("max_iter", "100")),
                stop=stop,
            )
        )
    return tests


def _parse_initial(raw: str, name: str) -> float | tuple[float, float]:
    values = [float(part.strip()) for part in raw.split(",") if part.strip()]
    if len(values) == 1:
        return values[0]
    if len(values) == 2:
        return (values[0], values[1])
    raise ValueError(f"[{name}] initial must have 1 or 2 numbers; got {len(values)}")
