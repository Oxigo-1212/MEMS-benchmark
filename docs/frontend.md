# MEMS-benchmark Frontend Specification

- **Purpose:** Specify the `.txt` dataset grammar, parsing pipeline, and validation rules for the configuration frontend.
- **For:** Frontend engineers implementing `benchmark/frontend/`.
- **Version:** 0.1.0 (2026-11-29)
- **Instead of this:** Read [the shared interface contract](contract.md) for shared types and error classes, or read [the backend specification](backend.md) for solver algorithms.

## Contents

- [1. Summary](#1-summary)
- [2. Plain-Text Configuration Grammar](#2-plain-text-configuration-grammar)
- [3. Parsing Pipeline](#3-parsing-pipeline)
- [4. Field and Method Validation Rules](#4-field-and-method-validation-rules)
- [5. Error Reporting](#5-error-reporting)
- [6. Example Dataset File](#6-example-dataset-file)

## 1. Summary

The frontend parses a plain-text (`.txt`) benchmark dataset into an immutable `BenchmarkSuite` defined in [the shared interface contract](contract.md). It uses only the Python 3.14 standard library and does not depend on any backend solver code.

The frontend engineer owns `benchmark/frontend/` and must expose `parse_benchmark_file(path: Path) -> BenchmarkSuite` and `parse_benchmark_text(text: str, source_name: str = "<memory>") -> BenchmarkSuite` from `benchmark/frontend/parser.py`. Every syntax or validation fault must raise `ConfigParseError` with the exact 1-based line number.

## 2. Plain-Text Configuration Grammar

A dataset file is UTF-8 encoded plain text read line by line. Each line falls into one of four syntactic categories:

1. **Blank or comment line:** Empty after stripping whitespace, or starting with `#` after leading whitespace. Ignored by the parser.
2. **Defaults header:** Exact token `[defaults]` (case-sensitive, surrounded by optional whitespace). Optional, and may appear at most once before the first `[case ...]` header.
3. **Case header:** `[case <case_id>]`, where `<case_id>` matches `^[A-Za-z0-9._-]+$`. Starts a new benchmark case and records its 1-based `source_line`.
4. **Key-value line:** `<key> = <value>`, split on the first `=` character. Trailing inline comments beginning with `#` (preceded by at least one whitespace character) are stripped from `<value>`.

### 2.1. Grammar rules and constraints

- **Encoding:** Files are opened with `encoding="utf-8"`. Invalid UTF-8 raises `ConfigParseError` at `line_number = 0`.
- **No bare keys:** Any `key = value` line appearing before `[defaults]` or a `[case ...]` header raises `ConfigParseError`.
- **No duplicate keys in a block:** Setting the same key twice inside `[defaults]` or inside one `[case ...]` block raises `ConfigParseError`.
- **No duplicate case IDs:** Two `[case <case_id>]` headers with the same `<case_id>` in one file raise `ConfigParseError`.
- **At least one case:** A file with zero `[case ...]` blocks raises `ConfigParseError` at `line_number = 0`.
- **Unknown keys:** Any key outside the allowed key table in Section 4.1 raises `ConfigParseError` on that key's line.

## 3. Parsing Pipeline

The parser processes input in five sequential stages. Keeping these stages separate allows each stage to report precise line numbers without mixing file I/O, syntax checks, and domain math.

```mermaid
flowchart LR
    RawText["Raw .txt text"] --> Scanner["1. Line Scanner"]
    Scanner --> Blocks["2. Block Assembler"]
    Blocks --> Merger["3. Defaults Merger"]
    Merger --> Typed["4. Type & Domain Validator"]
    Typed --> Suite["5. BenchmarkSuite"]
```

The diagram shows five sequential stages from raw text to `BenchmarkSuite`. The line scanner strips comments and classifies lines, the block assembler groups them into defaults and raw case maps, the defaults merger applies inherited values, the validator converts types and enforces domain rules, and the final stage builds immutable `BenchmarkCase` objects.

### 3.1. Internal data structures

Use these internal structures in `benchmark/frontend/parser.py`:

- **`RawEntry(key: str, value: str, line_number: int)`:** Frozen dataclass storing one parsed key-value assignment and its exact 1-based line number.
- **`RawBlock(case_id: str | None, header_line: int, entries: dict[str, RawEntry])`:** Maps each key name (`str`) to its `RawEntry`. `case_id` is `None` for the `[defaults]` block and a non-empty `str` for a case block.

### 3.2. Stage-by-stage execution order

1. **Line scan:** Iterate over `text.splitlines()` with 1-based `line_number`. Strip leading and trailing whitespace. Skip empty lines and lines starting with `#`.
2. **Block assembly:** Match `[defaults]` or `[case <id>]` headers to open a new `RawBlock`. Parse all other lines as `key = value`, strip trailing ` #...` comments, and insert a `RawEntry` into the current `RawBlock.entries` map. Reject keys outside a block, duplicate keys, or `[defaults]` appearing after any case.
3. **Defaults merge:** For each case `RawBlock`, construct a merged `dict[str, RawEntry]` starting from the `[defaults]` entries and overriding with the case's own entries. Preserving each `RawEntry.line_number` ensures errors in inherited defaults still point to the line in `[defaults]`.
4. **Type and domain validation:** Convert each key to its target Python type (`MethodName`, `float`, `int`, `StopCriterion`), check numeric bounds, and enforce the method-specific parameter matrix in Section 4.2.
5. **Suite construction:** Build one frozen `BenchmarkCase` per case block in file order and return `BenchmarkSuite(source_path=source_name, cases=tuple(cases))`.

## 4. Field and Method Validation Rules

### 4.1. Allowed keys and scalar constraints

The table below fits an 80-column view and defines every valid key.

| Key | Target Type | Required | Constraint |
| :--- | :--- | :--- | :--- |
| `method` | `MethodName` | Yes | One of the 5 `MethodName` values (lowercase). |
| `r` | `float` | Yes | Finite float, `r > 0.0`. |
| `u0` | `float` | Method-dependent | Finite float. |
| `u1` | `float` | Method-dependent | Finite float, `u1 != u0`. |
| `bracket_a` | `float` | Method-dependent | Finite float. |
| `bracket_b` | `float` | Method-dependent | Finite float, `bracket_a < bracket_b`. |
| `tol` | `float` | No (default `1e-10`) | Finite float, `tol > 0.0`. |
| `max_iter` | `int` | No (default `100`) | Base-10 integer, `max_iter >= 1`. |
| `stop_criterion` | `StopCriterion` | No (default `both`) | `step`, `residual`, or `both`. |

Reject `nan`, `inf`, and `-inf` for all `float` fields using `math.isfinite`. Reject float strings such as `10.0` for `max_iter` by parsing with `int(raw)` only.

### 4.2. Method-specific initial-value rules

Each method requires an exact set of initial-value keys and forbids the unused ones. The frontend validates only that the right keys are present for the chosen `MethodName`; it implements no solver math. Providing a forbidden key raises `ConfigParseError` rather than being silently ignored, because silent ignoring hides configuration mistakes.

| Method | Required keys | Forbidden keys |
| :--- | :--- | :--- |
| `newton` | `u0` | `u1`, `bracket_a`, `bracket_b` |
| `secant` | `u0`, `u1` | `bracket_a`, `bracket_b` |
| `bisection` | `bracket_a`, `bracket_b` | `u0`, `u1` |
| `secant_swap` | `bracket_a`, `bracket_b` | `u0`, `u1` |
| `secant_fixed` | `bracket_a`, `bracket_b` | `u0`, `u1` |

The frontend does not check whether $f(a)$ and $f(b)$ have opposite signs or whether $r \le 1$. Sign-change checks and pull-in behavior belong to the backend so the benchmark can test invalid brackets and supercritical loads ($r > 1$).

### 4.3. Inherited defaults and forbidden keys

A `[defaults]` block may contain only shared keys (`r`, `tol`, `max_iter`, `stop_criterion`, `method`). If `[defaults]` sets `u0` and a later case selects `bisection`, validation raises `ConfigParseError` on the conflicting key. Document this behavior clearly in error messages so authors keep initial guesses inside each `[case ...]` block.

## 5. Error Reporting

Every parse or validation failure raises `ConfigParseError(source_name, line_number, detail)`. Format `__str__` as:

```text
{source_name}:{line_number}: {detail}
```

Each error message must name the failing field or syntax construct, state the expected format or range, and show what went wrong:

- **Missing `=`:** `expected 'key = value' assignment`
- **Unknown key:** `unknown key 'alpha'; allowed keys are method, r, u0, u1, bracket_a, bracket_b, tol, max_iter, stop_criterion`
- **Invalid float bound:** `r must be a finite number greater than 0; got -0.1`
- **Method mismatch:** `method 'newton' forbids key 'bracket_a'; provide only 'u0'`
- **Missing required key:** `case 'near_pullin' using method 'secant' is missing required key 'u1'`

## 6. Example Dataset File

```text
# MEMS 1D pull-in benchmark dataset
[defaults]
tol = 1e-12
max_iter = 100
stop_criterion = both

[case nominal_bisection]
method = bisection
r = 0.9
bracket_a = 0.0
bracket_b = 0.33

[case nominal_newton]
method = newton
r = 0.9
u0 = 0.10

[case near_pullin_secant]
method = secant
r = 0.999999  # 1 - 1e-6 below pull-in
u0 = 0.25
u1 = 0.30

[case near_pullin_secant_swap]
method = secant_swap
r = 0.999999
bracket_a = 0.0
bracket_b = 0.3333

[case near_pullin_secant_fixed]
method = secant_fixed
r = 0.999999
bracket_a = 0.0
bracket_b = 0.3333
```
