"""Shared exception classes for MEMS-benchmark (contract.md, Section 5)."""


class BenchmarkError(Exception):
    """Base exception for all domain errors in `benchmark`."""


class ConfigParseError(BenchmarkError):
    """Raised by the frontend when `.txt` syntax, types, or constraints fail.

    `line_number` is 1-based; `0` means the fault is not tied to one line
    (invalid UTF-8, or a file without any `[case ...]` block).
    """

    def __init__(self, source_name: str, line_number: int, detail: str) -> None:
        super().__init__(source_name, line_number, detail)
        self.source_name = source_name
        self.line_number = line_number
        self.detail = detail

    def __str__(self) -> str:
        return f"{self.source_name}:{self.line_number}: {self.detail}"


class UnsupportedMethodError(BenchmarkError):
    """Raised by `solve_case` if an unknown `MethodName` is passed."""