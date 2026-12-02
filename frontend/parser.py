"""Plain-text (.txt) dataset parser for MEMS-benchmark (frontend.md).

The parser runs five sequential stages so that every stage can report exact
1-based line numbers:

    1. line scan          -> (line_number, stripped_line) pairs
    2. block assembly     -> RawBlock for [defaults] and for each [case <id>]
    3. defaults merge     -> merged dict[str, RawEntry] per case
    4. type/domain checks -> typed values, method-specific key matrix
    5. suite construction -> BenchmarkSuite of frozen BenchmarkCase objects

It uses only the standard library and contains no solver math.
"""

import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TypeVar

from errors import ConfigParseError
from models import BenchmarkCase, BenchmarkSuite, MethodName, StopCriterion

# --- Grammar constants ------------------------------------------------------

_DEFAULTS_HEADER = "[defaults]"
_CASE_HEADER_RE = re.compile(r"\[case\s+(.+?)\s*\]")
_CASE_ID_RE = re.compile(r"[A-Za-z0-9._-]+")
# An inline comment is a '#' preceded by at least one whitespace character.
_INLINE_COMMENT_RE = re.compile(r"\s#")

_ALLOWED_KEYS = (
    "method",
    "r",
    "u0",
    "u1",
    "bracket_a",
    "bracket_b",
    "tol",
    "max_iter",
    "stop_criterion",
)
# Keys that a [defaults] block may set (frontend.md, Section 4.3).
_SHARED_KEYS = ("method", "r", "tol", "max_iter", "stop_criterion")
_INITIAL_KEYS = ("u0", "u1", "bracket_a", "bracket_b")

# Required initial-value keys per method; every other initial key is forbidden
# (frontend.md, Section 4.2).
_REQUIRED_INITIAL_KEYS: dict[MethodName, tuple[str, ...]] = {
    MethodName.NEWTON: ("u0",),
    MethodName.SECANT: ("u0", "u1"),
    MethodName.BISECTION: ("bracket_a", "bracket_b"),
    MethodName.SECANT_SWAP: ("bracket_a", "bracket_b"),
    MethodName.SECANT_FIXED: ("bracket_a", "bracket_b"),
}

DEFAULT_TOL = 1e-10
DEFAULT_MAX_ITER = 100
DEFAULT_STOP_CRITERION = StopCriterion.BOTH

_E = TypeVar("_E", bound=StrEnum)


# --- Internal data structures (frontend.md, Section 3.1) --------------------


@dataclass(frozen=True, slots=True)
class RawEntry:
    """One `key = value` assignment and its exact 1-based line number."""

    key: str
    value: str
    line_number: int


@dataclass(slots=True)
class RawBlock:
    """A `[defaults]` block (`case_id is None`) or a `[case <id>]` block."""

    case_id: str | None
    header_line: int
    entries: dict[str, RawEntry]


# --- Public API -------------------------------------------------------------


def parse_benchmark_file(path: Path) -> BenchmarkSuite:
    """Parse a UTF-8 dataset file into a `BenchmarkSuite`."""
    path = Path(path)
    source_name = str(path)
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ConfigParseError(
            source_name,
            0,
            f"file is not valid UTF-8 ({exc.reason} at byte {exc.start})",
        ) from exc
    return parse_benchmark_text(text, source_name)


def parse_benchmark_text(text: str, source_name: str = "<memory>") -> BenchmarkSuite:
    """Parse dataset text into a `BenchmarkSuite`."""
    if text.startswith("\ufeff"):  # UTF-8 BOM written by some Windows editors
        text = text[1:]

    defaults, case_blocks = _assemble_blocks(_scan_lines(text), source_name)

    cases: list[BenchmarkCase] = []
    for block, case_id in case_blocks:
        merged = _merge_defaults(defaults, block)
        cases.append(_build_case(case_id, block.header_line, merged, source_name))
    return BenchmarkSuite(source_path=source_name, cases=tuple(cases))


# --- Stage 1: line scan -----------------------------------------------------


def _scan_lines(text: str) -> Iterator[tuple[int, str]]:
    """Yield `(line_number, stripped_line)` for every non-blank, non-comment line."""
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        yield line_number, line


# --- Stage 2: block assembly ------------------------------------------------


def _assemble_blocks(
    lines: Iterable[tuple[int, str]], source_name: str
) -> tuple[RawBlock | None, list[tuple[RawBlock, str]]]:
    """Group lines into the optional defaults block and the ordered case blocks.

    Returns `(defaults_or_None, [(case_block, case_id), ...])`.
    """
    defaults: RawBlock | None = None
    cases: list[tuple[RawBlock, str]] = []
    first_case_line: dict[str, int] = {}
    current: RawBlock | None = None

    for line_number, line in lines:
        if line.startswith("["):
            case_id = _parse_header(line, line_number, source_name)
            if case_id is None:  # [defaults]
                if cases:
                    raise ConfigParseError(
                        source_name,
                        line_number,
                        "[defaults] must appear before the first [case ...] header",
                    )
                if defaults is not None:
                    raise ConfigParseError(
                        source_name,
                        line_number,
                        "duplicate [defaults] header; first one is on line "
                        f"{defaults.header_line}",
                    )
                defaults = RawBlock(None, line_number, {})
                current = defaults
            else:
                if case_id in first_case_line:
                    raise ConfigParseError(
                        source_name,
                        line_number,
                        f"duplicate case id '{case_id}'; first defined on line "
                        f"{first_case_line[case_id]}",
                    )
                first_case_line[case_id] = line_number
                current = RawBlock(case_id, line_number, {})
                cases.append((current, case_id))
            continue

        entry = _parse_entry(line, line_number, source_name)
        if current is None:
            raise ConfigParseError(
                source_name,
                line_number,
                f"key '{entry.key}' appears before any [defaults] or [case ...] "
                "header; put every assignment inside a block",
            )
        _check_key_allowed(entry, current, source_name)
        previous = current.entries.get(entry.key)
        if previous is not None:
            raise ConfigParseError(
                source_name,
                line_number,
                f"duplicate key '{entry.key}'; first set on line {previous.line_number}",
            )
        current.entries[entry.key] = entry

    if not cases:
        raise ConfigParseError(
            source_name,
            0,
            "no [case <case_id>] block found; at least one case is required",
        )
    return defaults, cases


def _parse_header(line: str, line_number: int, source_name: str) -> str | None:
    """Return `None` for `[defaults]`, or the case id for `[case <case_id>]`."""
    if line == _DEFAULTS_HEADER:
        return None
    match = _CASE_HEADER_RE.fullmatch(line)
    if match is None:
        raise ConfigParseError(
            source_name,
            line_number,
            f"invalid header '{line}'; expected '[defaults]' or '[case <case_id>]'",
        )
    case_id = match.group(1)
    if _CASE_ID_RE.fullmatch(case_id) is None:
        raise ConfigParseError(
            source_name,
            line_number,
            f"case_id '{case_id}' is invalid; use only letters, digits, '.', '_' and '-'",
        )
    return case_id


def _parse_entry(line: str, line_number: int, source_name: str) -> RawEntry:
    """Split `key = value` on the first '=' and strip a trailing ` # comment`."""
    key, separator, raw_value = line.partition("=")
    key = key.strip()
    if not separator or not key:
        raise ConfigParseError(
            source_name, line_number, "expected 'key = value' assignment"
        )
    comment = _INLINE_COMMENT_RE.search(raw_value)
    if comment is not None:
        raw_value = raw_value[: comment.start()]
    value = raw_value.strip()
    if not value:
        raise ConfigParseError(
            source_name,
            line_number,
            f"key '{key}' has an empty value; expected 'key = value' assignment",
        )
    return RawEntry(key, value, line_number)


def _check_key_allowed(entry: RawEntry, block: RawBlock, source_name: str) -> None:
    if entry.key not in _ALLOWED_KEYS:
        raise ConfigParseError(
            source_name,
            entry.line_number,
            f"unknown key '{entry.key}'; allowed keys are {', '.join(_ALLOWED_KEYS)}",
        )
    if block.case_id is None and entry.key not in _SHARED_KEYS:
        raise ConfigParseError(
            source_name,
            entry.line_number,
            f"key '{entry.key}' is not allowed in [defaults]; [defaults] may only set "
            f"{', '.join(_SHARED_KEYS)}. Put initial guesses and brackets inside "
            "each [case ...] block",
        )


# --- Stage 3: defaults merge ------------------------------------------------


def _merge_defaults(defaults: RawBlock | None, case: RawBlock) -> dict[str, RawEntry]:
    """Start from `[defaults]` and override with the case's own entries.

    Each `RawEntry` keeps its original line number, so an error in an inherited
    value still points to the line inside `[defaults]`.
    """
    merged: dict[str, RawEntry] = dict(defaults.entries) if defaults else {}
    merged.update(case.entries)
    return merged


# --- Stage 4 + 5: validation and case construction --------------------------


def _build_case(
    case_id: str,
    header_line: int,
    merged: dict[str, RawEntry],
    source_name: str,
) -> BenchmarkCase:
    method_entry = merged.get("method")
    if method_entry is None:
        raise ConfigParseError(
            source_name,
            header_line,
            f"case '{case_id}' is missing required key 'method'",
        )
    method = _to_enum(method_entry, MethodName, source_name)
    required = _REQUIRED_INITIAL_KEYS[method]

    # Forbidden initial keys: report the one that appears first in the file.
    forbidden = sorted(
        (merged[key] for key in _INITIAL_KEYS if key in merged and key not in required),
        key=lambda entry: entry.line_number,
    )
    if forbidden:
        offender = forbidden[0]
        provide = " and ".join(f"'{key}'" for key in required)
        raise ConfigParseError(
            source_name,
            offender.line_number,
            f"method '{method.value}' forbids key '{offender.key}'; provide only {provide}",
        )

    for key in ("r", *required):
        if key not in merged:
            raise ConfigParseError(
                source_name,
                header_line,
                f"case '{case_id}' using method '{method.value}' "
                f"is missing required key '{key}'",
            )

    r = _to_float(merged["r"], source_name, "a finite number greater than 0", positive=True)
    u0 = _optional_float(merged.get("u0"), source_name)
    u1 = _optional_float(merged.get("u1"), source_name)
    bracket_a = _optional_float(merged.get("bracket_a"), source_name)
    bracket_b = _optional_float(merged.get("bracket_b"), source_name)

    tol_entry = merged.get("tol")
    tol = (
        _to_float(tol_entry, source_name, "a finite number greater than 0", positive=True)
        if tol_entry is not None
        else DEFAULT_TOL
    )
    max_iter_entry = merged.get("max_iter")
    max_iter = (
        _to_max_iter(max_iter_entry, source_name)
        if max_iter_entry is not None
        else DEFAULT_MAX_ITER
    )
    stop_entry = merged.get("stop_criterion")
    stop_criterion = (
        _to_enum(stop_entry, StopCriterion, source_name)
        if stop_entry is not None
        else DEFAULT_STOP_CRITERION
    )

    if u0 is not None and u1 is not None and u1 == u0:
        raise ConfigParseError(
            source_name,
            merged["u1"].line_number,
            f"u1 must differ from u0; both are {u0!r}",
        )
    if bracket_a is not None and bracket_b is not None and not bracket_a < bracket_b:
        raise ConfigParseError(
            source_name,
            merged["bracket_b"].line_number,
            "bracket_b must be greater than bracket_a; "
            f"got bracket_a = {bracket_a!r} and bracket_b = {bracket_b!r}",
        )

    return BenchmarkCase(
        case_id=case_id,
        method=method,
        r=r,
        u0=u0,
        u1=u1,
        bracket_a=bracket_a,
        bracket_b=bracket_b,
        tol=tol,
        max_iter=max_iter,
        stop_criterion=stop_criterion,
        source_line=header_line,
    )


# --- Typed value converters -------------------------------------------------


def _to_float(
    entry: RawEntry, source_name: str, expected: str, *, positive: bool = False
) -> float:
    """Convert to a finite float (rejects nan/inf); optionally require > 0."""
    try:
        number = float(entry.value)
    except ValueError:
        number = math.nan
    if not math.isfinite(number) or (positive and number <= 0.0):
        raise ConfigParseError(
            source_name,
            entry.line_number,
            f"{entry.key} must be {expected}; got {entry.value}",
        )
    return number


def _optional_float(entry: RawEntry | None, source_name: str) -> float | None:
    if entry is None:
        return None
    return _to_float(entry, source_name, "a finite number")


def _to_max_iter(entry: RawEntry, source_name: str) -> int:
    """Base-10 integer >= 1; strings such as '10.0' are rejected by `int()`."""
    try:
        number = int(entry.value)
    except ValueError:
        number = 0
    if number < 1:
        raise ConfigParseError(
            source_name,
            entry.line_number,
            f"max_iter must be an integer greater than or equal to 1; got {entry.value}",
        )
    return number


def _to_enum(entry: RawEntry, enum_type: type[_E], source_name: str) -> _E:
    """Convert to a lowercase `StrEnum` member such as `MethodName`."""
    try:
        return enum_type(entry.value)
    except ValueError:
        options = ", ".join(member.value for member in enum_type)
        raise ConfigParseError(
            source_name,
            entry.line_number,
            f"{entry.key} must be one of {options}; got {entry.value}",
        ) from None