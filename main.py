import csv
import sys
from pathlib import Path

from objects import BenchmarkTest, Result
from parser import parse_tests
from solver import solve_all

CSV_FIELDS = (
    "name",
    "method",
    "r",
    "gamma",
    "initial",
    "stop",
    "tol",
    "iterations",
    "f_evals",
    "df_evals",
    "root",
    "last_step",
    "residual",
    "abs_error",
    "status",
    "branch",
    "post_check",
)


def export_csv(tests: list[BenchmarkTest], results: list[Result], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_FIELDS)
        for test, res in zip(tests, results, strict=True):
            writer.writerow([
                res.name,
                res.method,
                test.r,
                1.0 - test.r,
                test.initial,
                test.stop,
                test.tol,
                res.iterations,
                res.f_evals,
                res.df_evals,
                "" if res.root is None else res.root,
                "" if res.last_step is None else res.last_step,
                "" if res.residual is None else res.residual,
                "" if res.abs_error is None else res.abs_error,
                res.status,
                res.branch or "",
                res.post_check,
            ])


def main() -> None:
    paths = [Path(arg) for arg in sys.argv[1:]] or [Path("tests.txt")]
    for path in paths:
        tests = parse_tests(path)
        results = solve_all(tests)
        out_csv = Path("results") / f"{path.stem}.csv"
        export_csv(tests, results, out_csv)
        ok = sum(res.converged for res in results)
        print(f"{path} -> {out_csv} ({ok}/{len(results)} converged)")


if __name__ == "__main__":
    main()
