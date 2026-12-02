from pathlib import Path
from frontend import parse_benchmark_file

suite = parse_benchmark_file(Path("datasets/example.txt"))
for case in suite.cases:
    print(case.case_id, case.method, case.r)