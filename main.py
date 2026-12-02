"""Run the MEMS benchmark on a text dataset."""

import argparse
from pathlib import Path

from backend import solve_case
from errors import ConfigParseError
from frontend import parse_benchmark_file

_EXAMPLE = Path(__file__).resolve().parent / "datasets" / "example.txt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", type=Path, default=_EXAMPLE)
    args = parser.parse_args()
    try:
        suite = parse_benchmark_file(args.dataset)
    except (ConfigParseError, OSError) as exc:
        parser.error(str(exc))

    print("Case\tMethod\tStatus\tRoot\tResidual\tIterations\tf evals\tdf evals\tMessage")
    for case in suite.cases:
        result = solve_case(case)
        root = "-" if result.root is None else f"{result.root:.12g}"
        residual = "-" if result.residual is None else f"{result.residual:.6g}"
        print(
            f"{result.case_id}\t{result.method}\t{result.status}\t{root}\t{residual}\t"
            f"{result.iterations}\t{result.function_evals}\t{result.derivative_evals}\t"
            f"{result.message}"
        )


if __name__ == "__main__":
    main()
