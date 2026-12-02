"""Tests for frontend.parser (stdlib `unittest` only).

Run from the project root (the folder that contains main.py):

    python -m unittest tests.test_frontend_parser -v
"""

import tempfile
import unittest
from pathlib import Path

from errors import ConfigParseError
from frontend import parse_benchmark_file, parse_benchmark_text
from models import MethodName, StopCriterion

EXAMPLE_PATH = Path(__file__).resolve().parent.parent / "datasets" / "example.txt"

NEWTON_CASE = "[case a]\nmethod = newton\nr = 0.9\nu0 = 0.1\n"


class ValidDatasetTests(unittest.TestCase):
    def test_example_file_parses_five_cases_in_order(self) -> None:
        suite = parse_benchmark_file(EXAMPLE_PATH)
        self.assertEqual(suite.source_path, str(EXAMPLE_PATH))
        self.assertEqual(
            [case.method for case in suite.cases],
            [
                MethodName.BISECTION,
                MethodName.NEWTON,
                MethodName.SECANT,
                MethodName.SECANT_SWAP,
                MethodName.SECANT_FIXED,
            ],
        )

    def test_defaults_are_inherited_and_inline_comment_is_stripped(self) -> None:
        suite = parse_benchmark_file(EXAMPLE_PATH)
        secant = suite.cases[2]
        self.assertEqual(secant.case_id, "near_pullin_secant")
        self.assertEqual(secant.r, 0.999999)
        self.assertEqual((secant.u0, secant.u1), (0.25, 0.30))
        self.assertEqual((secant.bracket_a, secant.bracket_b), (None, None))
        self.assertEqual(secant.tol, 1e-12)
        self.assertEqual(secant.max_iter, 100)
        self.assertEqual(secant.stop_criterion, StopCriterion.BOTH)

    def test_source_line_is_header_line(self) -> None:
        suite = parse_benchmark_file(EXAMPLE_PATH)
        self.assertEqual(suite.cases[0].source_line, 7)

    def test_builtin_defaults_when_no_defaults_block(self) -> None:
        case = parse_benchmark_text(NEWTON_CASE).cases[0]
        self.assertEqual(case.tol, 1e-10)
        self.assertEqual(case.max_iter, 100)
        self.assertEqual(case.stop_criterion, StopCriterion.BOTH)

    def test_case_overrides_defaults(self) -> None:
        text = "[defaults]\ntol = 1e-6\n" + NEWTON_CASE + "tol = 1e-3\nmax_iter = 5\n"
        case = parse_benchmark_text(text).cases[0]
        self.assertEqual(case.tol, 1e-3)
        self.assertEqual(case.max_iter, 5)

    def test_defaults_may_set_method(self) -> None:
        text = "[defaults]\nmethod = newton\n[case a]\nr = 0.5\nu0 = 0.1\n"
        self.assertEqual(parse_benchmark_text(text).cases[0].method, MethodName.NEWTON)

    def test_supercritical_load_and_invalid_bracket_pass_frontend(self) -> None:
        # Sign checks and r <= 1 belong to the backend, not the frontend.
        text = "[case a]\nmethod = bisection\nr = 2.5\nbracket_a = 0.5\nbracket_b = 0.9\n"
        self.assertEqual(parse_benchmark_text(text).cases[0].r, 2.5)

    def test_utf8_bom_is_ignored(self) -> None:
        text = "\ufeff# comment\n" + NEWTON_CASE
        self.assertEqual(len(parse_benchmark_text(text).cases), 1)


class ErrorTests(unittest.TestCase):
    def assert_error(self, text: str, line: int, fragment: str) -> ConfigParseError:
        with self.assertRaises(ConfigParseError) as ctx:
            parse_benchmark_text(text, "test.txt")
        error = ctx.exception
        self.assertEqual(error.line_number, line, str(error))
        self.assertIn(fragment, error.detail)
        self.assertEqual(error.source_name, "test.txt")
        return error

    def test_str_format(self) -> None:
        error = self.assert_error("[case a]\nmethod newton\n", 2, "expected 'key = value'")
        self.assertEqual(str(error), f"test.txt:2: {error.detail}")

    def test_unknown_key(self) -> None:
        self.assert_error(NEWTON_CASE + "alpha = 1\n", 5, "unknown key 'alpha'; allowed keys are method, r")

    def test_bare_key_before_any_block(self) -> None:
        self.assert_error("r = 1\n" + NEWTON_CASE, 1, "appears before any")

    def test_duplicate_key(self) -> None:
        self.assert_error(NEWTON_CASE + "r = 0.8\n", 5, "duplicate key 'r'")

    def test_duplicate_case_id(self) -> None:
        self.assert_error(NEWTON_CASE + NEWTON_CASE, 5, "duplicate case id 'a'")

    def test_invalid_case_id(self) -> None:
        self.assert_error("[case bad id]\n", 1, "case_id 'bad id' is invalid")

    def test_invalid_header(self) -> None:
        self.assert_error("[Defaults]\n", 1, "invalid header")

    def test_empty_file_has_no_cases(self) -> None:
        self.assert_error("# only a comment\n", 0, "at least one case")

    def test_defaults_after_case(self) -> None:
        self.assert_error(NEWTON_CASE + "[defaults]\n", 5, "before the first [case")

    def test_duplicate_defaults(self) -> None:
        self.assert_error("[defaults]\n[defaults]\n" + NEWTON_CASE, 2, "duplicate [defaults]")

    def test_initial_key_in_defaults(self) -> None:
        self.assert_error("[defaults]\nu0 = 0.1\n" + NEWTON_CASE, 2, "not allowed in [defaults]")

    def test_negative_r(self) -> None:
        text = "[case a]\nmethod = newton\nr = -0.1\nu0 = 0.1\n"
        self.assert_error(text, 3, "r must be a finite number greater than 0; got -0.1")

    def test_nan_and_inf_rejected(self) -> None:
        for bad in ("nan", "inf", "-inf"):
            with self.subTest(bad=bad):
                text = f"[case a]\nmethod = newton\nr = 0.9\nu0 = {bad}\n"
                self.assert_error(text, 4, "u0 must be a finite number")

    def test_max_iter_must_be_integer(self) -> None:
        self.assert_error(NEWTON_CASE + "max_iter = 10.0\n", 5, "max_iter must be an integer")
        self.assert_error(NEWTON_CASE + "max_iter = 0\n", 5, "max_iter must be an integer")

    def test_bad_method_and_stop_criterion(self) -> None:
        self.assert_error("[case a]\nmethod = Newton\n", 2, "method must be one of")
        self.assert_error(NEWTON_CASE + "stop_criterion = both2\n", 5, "stop_criterion must be one of")

    def test_missing_method(self) -> None:
        self.assert_error("[case a]\nr = 0.9\n", 1, "case 'a' is missing required key 'method'")

    def test_missing_required_initial_key(self) -> None:
        text = "[case near_pullin]\nmethod = secant\nr = 0.9\nu0 = 0.25\n"
        self.assert_error(
            text, 1, "case 'near_pullin' using method 'secant' is missing required key 'u1'"
        )

    def test_missing_r(self) -> None:
        text = "[case a]\nmethod = newton\nu0 = 0.1\n"
        self.assert_error(text, 1, "is missing required key 'r'")

    def test_forbidden_key(self) -> None:
        self.assert_error(
            NEWTON_CASE + "bracket_a = 0.0\n",
            5,
            "method 'newton' forbids key 'bracket_a'; provide only 'u0'",
        )
        text = "[case a]\nmethod = bisection\nr = 0.9\nbracket_a = 0\nbracket_b = 1\nu0 = 0.1\n"
        self.assert_error(text, 6, "forbids key 'u0'; provide only 'bracket_a' and 'bracket_b'")

    def test_u1_must_differ_from_u0(self) -> None:
        text = "[case a]\nmethod = secant\nr = 0.9\nu0 = 0.3\nu1 = 0.3\n"
        self.assert_error(text, 5, "u1 must differ from u0")

    def test_bracket_order(self) -> None:
        text = "[case a]\nmethod = bisection\nr = 0.9\nbracket_a = 0.5\nbracket_b = 0.3\n"
        self.assert_error(text, 5, "bracket_b must be greater than bracket_a")

    def test_inherited_bad_value_points_to_defaults_line(self) -> None:
        text = "[defaults]\nr = -1\n" + NEWTON_CASE.replace("r = 0.9\n", "")
        self.assert_error(text, 2, "r must be a finite number greater than 0")

    def test_empty_value(self) -> None:
        self.assert_error("[case a]\nmethod =\n", 2, "has an empty value")

    def test_comment_only_value_is_empty(self) -> None:
        self.assert_error("[case a]\nmethod = # newton\n", 2, "has an empty value")

    def test_invalid_utf8_file_reports_line_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.txt"
            path.write_bytes(b"[case a]\nmethod = \xff\xfe\n")
            with self.assertRaises(ConfigParseError) as ctx:
                parse_benchmark_file(path)
        self.assertEqual(ctx.exception.line_number, 0)
        self.assertIn("UTF-8", ctx.exception.detail)


if __name__ == "__main__":
    unittest.main()