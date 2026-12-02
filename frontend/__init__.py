"""Configuration frontend: parses `.txt` datasets into a `BenchmarkSuite`."""

from .parser import parse_benchmark_file, parse_benchmark_text

__all__ = ["parse_benchmark_file", "parse_benchmark_text"]