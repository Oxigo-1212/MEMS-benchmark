"""Contract tests for the numerical backend and its parser integration."""

import unittest
from dataclasses import replace
from pathlib import Path
from typing import cast

from backend import solve_case
from backend.solver import force_derivative, force_residual
from errors import UnsupportedMethodError
from frontend import parse_benchmark_file
from models import BenchmarkCase, ConvergenceStatus, MethodName, StopCriterion

BRACKETED = (MethodName.BISECTION, MethodName.SECANT_SWAP, MethodName.SECANT_FIXED)
FALSE_POSITION = (MethodName.SECANT_SWAP, MethodName.SECANT_FIXED)
INITIAL_VALUES = {
    MethodName.BISECTION: {"bracket_a": 0.0, "bracket_b": 0.33},
    MethodName.NEWTON: {"u0": 0.10},
    MethodName.SECANT: {"u0": 0.10, "u1": 0.25},
    MethodName.SECANT_SWAP: {"bracket_a": 0.0, "bracket_b": 0.33},
    MethodName.SECANT_FIXED: {"bracket_a": 0.0, "bracket_b": 0.33},
}
DEFAULT_CASE = BenchmarkCase(
    case_id="nominal",
    method=MethodName.BISECTION,
    r=0.9,
    u0=None,
    u1=None,
    bracket_a=None,
    bracket_b=None,
    tol=1e-10,
    max_iter=100,
    stop_criterion=StopCriterion.BOTH,
    source_line=0,
)


def make_case(method: MethodName, **overrides) -> BenchmarkCase:
    return replace(DEFAULT_CASE, method=method, **(INITIAL_VALUES[method] | overrides))


class SolveCaseTests(unittest.TestCase):
    def test_model(self) -> None:
        self.assertEqual(force_residual(0.0, 1.0), -4.0 / 27.0)
        self.assertEqual(force_residual(1.0, 1.0), -4.0 / 27.0)
        self.assertEqual(force_derivative(0.0), 1.0)
        self.assertEqual(force_derivative(0.25), 0.1875)
        self.assertEqual(force_derivative(1.0 / 3.0), 0.0)

    def test_all_methods_converge_with_accurate_counts_and_history(self) -> None:
        for method in MethodName:
            with self.subTest(method=method):
                case = make_case(method, stop_criterion=StopCriterion.RESIDUAL)
                result = solve_case(case)
                self.assertEqual(result.status, ConvergenceStatus.CONVERGED)
                self.assertEqual(result.case_id, case.case_id)
                self.assertEqual(result.method, method)
                self.assertAlmostEqual(result.root, 0.2180780181457546, places=8)
                self.assertIsInstance(result.history, tuple)
                self.assertEqual(result.iterations, len(result.history))
                self.assertEqual(
                    [row.iteration for row in result.history],
                    list(range(1, result.iterations + 1)),
                )
                for row in result.history:
                    self.assertEqual(row.residual, force_residual(row.u, case.r))
                    self.assertGreaterEqual(row.step_size, 0.0)
                self.assertEqual(result.root, result.history[-1].u)
                self.assertEqual(result.residual, result.history[-1].residual)
                self.assertTrue(result.message)
                if method == MethodName.NEWTON:
                    self.assertEqual(result.function_evals, result.iterations + 1)
                    self.assertEqual(result.derivative_evals, result.iterations)
                else:
                    self.assertEqual(result.function_evals, result.iterations + 2)
                    self.assertEqual(result.derivative_evals, 0)

    def test_residual_can_stop_before_step(self) -> None:
        case = make_case(MethodName.BISECTION, tol=0.05, max_iter=1)
        for criterion, expected in (
            (StopCriterion.STEP, ConvergenceStatus.MAX_ITERATIONS),
            (StopCriterion.RESIDUAL, ConvergenceStatus.CONVERGED),
            (StopCriterion.BOTH, ConvergenceStatus.MAX_ITERATIONS),
        ):
            with self.subTest(criterion=criterion):
                result = solve_case(replace(case, stop_criterion=criterion))
                self.assertEqual(result.status, expected)
                self.assertEqual(result.history[0].step_size, 0.33)

    def test_step_can_stop_before_residual_at_tolerance(self) -> None:
        case = make_case(MethodName.NEWTON, u0=5.0, max_iter=1)
        step = solve_case(case).history[0].step_size
        for criterion, expected in (
            (StopCriterion.STEP, ConvergenceStatus.CONVERGED),
            (StopCriterion.RESIDUAL, ConvergenceStatus.MAX_ITERATIONS),
            (StopCriterion.BOTH, ConvergenceStatus.MAX_ITERATIONS),
        ):
            with self.subTest(criterion=criterion):
                result = solve_case(replace(case, tol=step, stop_criterion=criterion))
                self.assertEqual(result.status, expected)
                self.assertGreater(abs(result.residual), step)

    def test_exact_initial_roots(self) -> None:
        cases = [
            (make_case(MethodName.NEWTON, u0=0.25), 1),
            (make_case(MethodName.SECANT, u1=0.25), 2),
        ]
        for method in BRACKETED:
            cases.append((make_case(method, bracket_a=0.25), 2))
            cases.append((make_case(method, bracket_b=0.25), 2))
        for case, function_evals in cases:
            with self.subTest(case=case):
                result = solve_case(replace(case, r=243.0 / 256.0))
                self.assertEqual(result.status, ConvergenceStatus.CONVERGED)
                self.assertEqual((result.root, result.residual), (0.25, 0.0))
                self.assertEqual((result.iterations, result.history), (0, ()))
                self.assertEqual(result.function_evals, function_evals)
                self.assertEqual(result.derivative_evals, 0)

    def test_exact_iterate_overrides_step_tolerance(self) -> None:
        case = make_case(
            MethodName.BISECTION, r=243.0 / 256.0, bracket_a=0.125, bracket_b=0.375
        )
        result = solve_case(case)
        self.assertEqual(result.status, ConvergenceStatus.CONVERGED)
        self.assertEqual((result.iterations, result.root, result.residual), (1, 0.25, 0.0))
        self.assertGreater(result.history[0].step_size, case.tol)

    def test_invalid_brackets(self) -> None:
        for method in BRACKETED:
            for a, b, load, evaluations in (
                (0.3, 0.2, 0.9, 0),
                (0.0, 0.1, 0.9, 2),
                (0.0, 5e-202, 1e-200, 2),
            ):
                with self.subTest(method=method, a=a, b=b, load=load):
                    result = solve_case(make_case(method, bracket_a=a, bracket_b=b, r=load))
                    self.assertEqual(result.status, ConvergenceStatus.INVALID_BRACKET)
                    self.assertEqual((result.root, result.residual), (None, None))
                    self.assertEqual((result.iterations, result.function_evals), (0, evaluations))

    def test_zero_derivative_or_denominator(self) -> None:
        cases = [
            (make_case(MethodName.NEWTON, u0=1.0), 1.0, 1, 1),
            (make_case(MethodName.SECANT, u0=0.0, u1=1.0), 1.0, 2, 0),
        ]
        for method in FALSE_POSITION:
            cases.append((make_case(method, r=1e-16, bracket_b=1e-16), None, 2, 0))
        for case, root, function_evals, derivative_evals in cases:
            with self.subTest(method=case.method):
                result = solve_case(case)
                self.assertEqual(result.status, ConvergenceStatus.ZERO_DERIVATIVE)
                self.assertEqual(result.root, root)
                self.assertEqual(result.iterations, 0)
                self.assertEqual(result.function_evals, function_evals)
                self.assertEqual(result.derivative_evals, derivative_evals)

    def test_zero_derivative_after_one_completed_iteration(self) -> None:
        result = solve_case(make_case(MethodName.NEWTON, u0=0.0, r=27.0 / 4.0))
        self.assertEqual(result.status, ConvergenceStatus.ZERO_DERIVATIVE)
        self.assertEqual((result.root, result.residual, result.iterations), (1.0, -1.0, 1))
        self.assertEqual((result.function_evals, result.derivative_evals), (2, 2))

    def test_invalid_seed_is_guarded_before_evaluation(self) -> None:
        for seed in (float("inf"), float("nan"), 1e200):
            with self.subTest(seed=seed):
                result = solve_case(make_case(MethodName.NEWTON, u0=seed))
                self.assertEqual(result.status, ConvergenceStatus.DIVERGED)
                self.assertIsNone(result.root)
                self.assertEqual((result.iterations, result.function_evals), (0, 0))

    def test_divergent_update_preserves_last_finite_estimate(self) -> None:
        cases = (
            (make_case(MethodName.NEWTON, u0=0.0, r=1e20), 0.0, 1),
            (make_case(MethodName.SECANT, u0=0.0, u1=0.5, r=1e13), 0.5, 2),
        )
        for case, root, evaluations in cases:
            with self.subTest(method=case.method):
                result = solve_case(case)
                self.assertEqual(result.status, ConvergenceStatus.DIVERGED)
                self.assertEqual((result.root, result.residual), (root, force_residual(root, case.r)))
                self.assertEqual((result.iterations, result.function_evals), (0, evaluations))

    def test_secant_fixed_keeps_the_same_anchor_after_a_sign_change(self) -> None:
        case = make_case(
            MethodName.SECANT_FIXED, r=0.05, bracket_a=0.05, bracket_b=0.95, max_iter=3
        )
        first, second, third = solve_case(case).history
        self.assertGreater(first.residual, 0.0)
        self.assertLess(second.residual, 0.0)
        self.assertAlmostEqual(first.step_size, 0.90)
        self.assertEqual(second.step_size, abs(second.u - first.u))
        self.assertEqual(third.step_size, abs(third.u - second.u))

        anchor, anchor_f = 0.95, force_residual(0.95, case.r)
        expected = second.u - second.residual * (second.u - anchor) / (second.residual - anchor_f)
        self.assertEqual(third.u, expected)
        swap = solve_case(replace(case, method=MethodName.SECANT_SWAP))
        self.assertAlmostEqual(swap.history[2].step_size, second.u - first.u)
        self.assertNotEqual(swap.history[2].u, third.u)

    def test_supercritical_load_still_has_a_polynomial_root_above_one(self) -> None:
        case = make_case(MethodName.BISECTION, r=2.5, bracket_b=1.0)
        self.assertEqual(solve_case(case).status, ConvergenceStatus.INVALID_BRACKET)
        result = solve_case(replace(case, bracket_a=1.0, bracket_b=2.0))
        self.assertEqual(result.status, ConvergenceStatus.CONVERGED)
        self.assertGreater(result.root, 1.0)

    def test_unsupported_method(self) -> None:
        case = replace(DEFAULT_CASE, method=cast(MethodName, "unknown"))
        with self.assertRaises(UnsupportedMethodError):
            solve_case(case)

    def test_frontend_example(self) -> None:
        example = Path(__file__).resolve().parent.parent / "datasets" / "example.txt"
        results = [solve_case(case) for case in parse_benchmark_file(example).cases]
        self.assertEqual(
            [result.status for result in results],
            [
                ConvergenceStatus.CONVERGED,
                ConvergenceStatus.CONVERGED,
                ConvergenceStatus.CONVERGED,
                ConvergenceStatus.MAX_ITERATIONS,
                ConvergenceStatus.MAX_ITERATIONS,
            ],
        )
        self.assertEqual([result.iterations for result in results[-2:]], [100, 100])
