"""Unit tests verifying Section 3 analytical claims, Section 5 solver conventions, and edge cases."""

import math
from pathlib import Path

from mpmath import mp
import pytest

from methods import bisection
from objects import BenchmarkTest, Problem
from parser import parse_tests
from solver import run_test, solve_all


# --- Group 1: Analytical properties (Section 3) -----------------------------


def test_derivative_zero_at_pull_in() -> None:
    p = Problem(1.0)
    assert math.isclose(p.derivative(1.0 / 3.0), 0.0, abs_tol=1e-15)
    assert p.derivative(1.0) == 0.0


def test_derivative_matches_central_difference() -> None:
    p = Problem(0.9)
    h = 1e-7
    for u in (0.0, 0.2, 0.5, 0.8, 1.2):
        fd = (p.residual(u + h) - p.residual(u - h)) / (2.0 * h)
        assert math.isclose(p.derivative(u), fd, rel_tol=1e-8, abs_tol=1e-10)


def test_root_counts_by_r() -> None:
    below = Problem(0.9).reference_roots()
    assert below["stable"] is not None and below["unstable"] is not None and below["outside"] is not None
    assert 0.0 < float(below["stable"]) < 1.0 / 3.0 < float(below["unstable"]) < 1.0 < float(below["outside"])

    at_pi = Problem(1.0).reference_roots()
    with mp.workdps(50):
        assert at_pi["critical"] == mp.mpf(1) / 3
        assert at_pi["outside"] == mp.mpf(4) / 3

    above = Problem(1.01).reference_roots()
    assert above["stable"] is None and above["unstable"] is None and above["critical"] is None
    assert above["outside"] is not None and float(above["outside"]) > 4.0 / 3.0


def test_double_root_factorization_at_r_one() -> None:
    p = Problem(1.0)
    for u in (0.0, 0.2, 1.0 / 3.0, 0.7, 4.0 / 3.0, 1.5):
        factored = ((u - 1.0 / 3.0) ** 2) * (u - 4.0 / 3.0)
        assert math.isclose(p.residual(u), factored, abs_tol=1e-15)


def test_asymptotic_roots_approximation() -> None:
    for gamma in (1e-4, 1e-6, 1e-8):
        refs = Problem(1.0 - gamma).reference_roots()
        delta = (2.0 / math.sqrt(27.0)) * math.sqrt(gamma)
        u_s_approx = 1.0 / 3.0 - delta
        u_u_approx = 1.0 / 3.0 + delta
        assert abs(float(refs["stable"]) - u_s_approx) / delta < 0.01
        assert abs(float(refs["unstable"]) - u_u_approx) / delta < 0.01


def test_asymptotic_derivative_approximation() -> None:
    for gamma in (1e-4, 1e-6, 1e-8):
        p = Problem(1.0 - gamma)
        u_s = p.solve()
        assert u_s is not None
        approx = (4.0 / math.sqrt(27.0)) * math.sqrt(gamma)
        assert abs(p.derivative(u_s) - approx) / approx < 0.01


def test_reference_roots_match_trig_formula() -> None:
    p = Problem(0.9)
    refs = p.reference_roots()
    with mp.workdps(50):
        r_eff = mp.mpf(p.alpha) / (mp.mpf(4) / 27)
        phi = mp.acos(2 * r_eff - 1)
        trig_roots = sorted((mp.mpf(2) / 3) * (1 + mp.cos((phi + 2 * mp.pi * k) / 3)) for k in (0, 1, 2))
        assert abs(refs["stable"] - trig_roots[0]) < mp.mpf("1e-35")
        assert abs(refs["unstable"] - trig_roots[1]) < mp.mpf("1e-35")
        assert abs(refs["outside"] - trig_roots[2]) < mp.mpf("1e-35")


# --- Group 2: Solver wrapper, stopping rules, and labeling (Section 5) ------


def test_newton_eval_counts() -> None:
    res = run_test(BenchmarkTest("n", "newton", 0.9, 0.0, 1e-12, 100, "step"))
    assert res.status == "converged"
    assert res.f_evals == res.iterations + 1
    assert res.df_evals == res.iterations
    assert len(res.history) == res.iterations + 1


def test_secant_eval_counts() -> None:
    res = run_test(BenchmarkTest("s", "secant", 0.9, (0.0, 0.1), 1e-12, 100, "step"))
    assert res.status == "converged"
    assert res.f_evals == res.iterations + 2
    assert res.df_evals == 0
    assert len(res.history) == res.iterations + 1


def test_bisection_eval_counts_and_39_steps() -> None:
    res = run_test(BenchmarkTest("b", "bisection", 0.9, (0.0, 1.0 / 3.0), 1e-12, 200, "step"))
    assert res.status == "converged"
    assert res.iterations == 39
    assert res.f_evals == 41
    assert res.df_evals == 0
    assert res.abs_error is not None and res.abs_error <= 1e-12


def test_bisection_no_bracket_above_pull_in() -> None:
    res = run_test(BenchmarkTest("b", "bisection", 1.01, (0.0, 1.0 / 3.0), 1e-12, 200, "step"))
    assert res.status == "no_bracket"
    assert res.root is None
    assert res.branch == "unresolved"


def test_newton_double_root_ratio() -> None:
    res = run_test(BenchmarkTest("n", "newton", 1.0, 0.0, 1e-12, 100, "step"))
    assert res.status == "converged"
    errors = [abs(u - 1.0 / 3.0) for u in res.history]
    first_ratio = errors[1] / errors[0]
    mid_ratio = errors[12] / errors[11]
    assert math.isclose(first_ratio, 5.0 / 9.0, abs_tol=1e-6)
    assert abs(mid_ratio - 0.5) <= 0.02


def test_secant_double_root_ratio() -> None:
    res = run_test(BenchmarkTest("s", "secant", 1.0, (0.0, 0.1), 1e-8, 100, "step"))
    assert res.status == "converged"
    errors = [abs(u - 1.0 / 3.0) for u in res.history]
    mid_ratio = errors[15] / errors[14]
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    assert abs(mid_ratio - inv_phi) <= 0.02


def test_residual_vs_step_at_double_root() -> None:
    res_r, res_s = solve_all([
        BenchmarkTest("nr", "newton", 1.0, 0.0, 1e-12, 100, "residual"),
        BenchmarkTest("ns", "newton", 1.0, 0.0, 1e-12, 100, "step"),
    ])
    assert res_r.abs_error is not None and res_s.abs_error is not None
    assert 1e-7 < res_r.abs_error < 1e-5
    assert res_s.abs_error < 1e-8


def test_branch_labels_and_post_check() -> None:
    results = solve_all([
        BenchmarkTest("stable", "newton", 0.9, 0.0, 1e-12, 100, "residual"),
        BenchmarkTest("unstable", "newton", 0.9, 0.5, 1e-12, 100, "residual"),
        BenchmarkTest("outside", "newton", 0.9, 0.34, 1e-12, 100, "residual"),
        BenchmarkTest("critical", "newton", 1.0, 0.0, 1e-8, 100, "step"),
        BenchmarkTest("unresolved", "newton", 0.9, 0.0, 1e-12, 1, "step"),
    ])
    assert [r.branch for r in results] == ["stable", "unstable", "outside_domain", "critical", "unresolved"]
    assert results[0].post_check is True
    assert results[1].post_check is False
    assert results[2].post_check is False


def test_zero_derivative_and_zero_denominator() -> None:
    n_res, s_res = solve_all([
        BenchmarkTest("zd", "newton", 0.9, 1.0, 1e-12, 100, "step"),
        BenchmarkTest("zden", "secant", 0.9, (0.0, 1.0), 1e-12, 100, "step"),
    ])
    assert n_res.status == "zero_derivative"
    assert s_res.status == "zero_denominator"


def test_nonfinite_guard() -> None:
    res = run_test(BenchmarkTest("nf", "newton", 0.9, float("nan"), 1e-12, 100, "step"))
    assert res.status == "nonfinite"
    assert res.root is None


def test_verbose_prints_each_iteration(capsys) -> None:
    res = run_test(BenchmarkTest("v", "newton", 0.9, 0.1, 1e-10, 100, "step"), verbose=True)
    lines = [line for line in capsys.readouterr().out.splitlines() if "[v] iter" in line]
    assert len(lines) == res.iterations


def test_parser_reads_stop_mode_and_tests_txt(tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("[t1]\nmethod = newton\nr = 0.9\ninitial = 0.1\nstop = residual\n", encoding="utf-8")
    parsed = parse_tests(sample)
    assert len(parsed) == 1
    assert parsed[0].stop == "residual"
    assert len(parse_tests(Path(__file__).resolve().parent.parent / "tests.txt")) == 3


# --- Group 3: Conventions used for the report tables --------------------------


def test_newton_and_secant_do_not_stop_on_exact_zero_residual() -> None:
    # At gamma = 1e-1, f(u_6) rounds to exactly 0; Newton then takes a zero step and stops by (S) at n = 7.
    res = run_test(BenchmarkTest("n", "newton", 0.9, 0.0, 1e-12, 100, "step"))
    assert res.status == "converged"
    assert res.iterations == 7
    assert res.residual == 0.0 and res.last_step == 0.0


def test_error_at_pull_in_measured_against_float64_left_root() -> None:
    p = Problem(1.0)
    left = float(p.float64_left_root_at_pull_in())
    assert 2.8e-9 < 1.0 / 3.0 - left < 3.0e-9
    assert p.true_error(left) < 1e-16  # only the rounding of the root itself


def test_last_step_is_the_stopping_quantity() -> None:
    newton_res, secant_res, bisection_res = solve_all([
        BenchmarkTest("n", "newton", 0.9, 0.0, 1e-12, 100, "step"),
        BenchmarkTest("s", "secant", 0.9, (0.0, 0.1), 1e-12, 100, "step"),
        BenchmarkTest("b", "bisection", 0.9, (0.0, 1.0 / 3.0), 1e-12, 200, "step"),
    ])
    assert newton_res.last_step is not None and newton_res.last_step <= 1e-12
    assert secant_res.last_step is not None and secant_res.last_step <= 1e-12
    assert bisection_res.last_step is not None and bisection_res.last_step <= 1e-12


# --- Group 4: Edge cases and input validation --------------------------------


def test_zero_voltage_reference_roots_and_classification() -> None:
    p = Problem(0.0)
    refs = p.reference_roots()
    assert refs["stable"] == mp.mpf(0)
    assert refs["unstable"] is None
    assert refs["critical"] is None
    assert refs["outside"] == mp.mpf(1)
    assert p.solve() == 0.0
    assert p.classify_branch(0.0, "converged") == "stable"


def test_non_converged_outside_domain_is_unresolved() -> None:
    p = Problem(0.9)
    assert p.classify_branch(1.5, "max_iter") == "unresolved"
    assert p.classify_branch(1.5, "zero_denominator") == "unresolved"
    assert p.classify_branch(1.5, "converged") == "outside_domain"


def test_bisection_stops_immediately_on_exact_endpoint_root() -> None:
    gen = bisection((0.0, 1.0), lambda x: -x, lambda _x: -1.0)
    assert next(gen) == (0.0, 0.0, None)
    with pytest.raises(StopIteration) as exc_info:
        next(gen)
    assert exc_info.value.value == "converged"


def test_overflow_and_nonfinite_residual_do_not_crash() -> None:
    huge_res = run_test(BenchmarkTest("huge", "newton", 0.9, 1e160, 1e-12, 100, "step"))
    inf_f_res = run_test(BenchmarkTest("inf_f", "newton", 0.9, 1e105, 1e-12, 100, "step"))
    assert huge_res.status == "nonfinite" and huge_res.root is None
    assert inf_f_res.status == "nonfinite" and inf_f_res.root is None


def test_int_initial_accepted_and_bad_tuple_length_rejected() -> None:
    newton_res = run_test(BenchmarkTest("int_init", "newton", 0.9, 0, 1e-12, 100, "step"))
    secant_bad = run_test(BenchmarkTest("short_tuple", "secant", 0.9, (0.0,), 1e-12, 100, "step"))  # type: ignore[arg-type]
    assert newton_res.status == "converged"
    assert secant_bad.status == "nonfinite"


def test_parser_raises_on_missing_file_and_invalid_arity(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        parse_tests(tmp_path / "does_not_exist.txt")

    bad_arity = tmp_path / "bad_arity.txt"
    bad_arity.write_text("[t1]\nmethod = newton\nr = 0.9\ninitial = 0.0, 0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="requires 1 initial"):
        parse_tests(bad_arity)


def test_solver_validates_stop_mode() -> None:
    with pytest.raises(ValueError, match="Unsupported stop mode"):
        run_test(BenchmarkTest("bad_stop", "newton", 0.9, 0.0, 1e-12, 100, "bogus"))
