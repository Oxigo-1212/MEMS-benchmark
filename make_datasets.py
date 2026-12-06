"""Generate the large INI datasets (E2 grid, E2 secant-h check, E3b) in the same format as datasets/e1.txt.

E1 and E3 are small and kept as hand-written files. Run once: `uv run python make_datasets.py`.
Floats are written with repr() so that the parser reads back exactly the same float64 values.
"""

from pathlib import Path

DATASETS = Path("datasets")
BISECTION_BRACKET = (0.0, 1.0 / 3.0)

# E2: 10 000 starting points u0 = k * 1e-4 on [0, 1), r = 0.9, stop = residual, tol = 1e-12
E2_R = 0.9
E2_TOL = 1e-12
E2_GRID = [k * 1e-4 for k in range(10000)]
E2_SECANT_H = 0.01
# E2 check: secant pair (u0, u0 + h) for several h on the same grid
E2H_LIST = (0.05, 0.02, 0.01, 0.005, 0.001, 1e-4, 1e-5, 1e-6)
# E3b: gamma = 1e-1..1e-10, tol in {1e-8, 1e-12}, (R) and (S), starting points as in E1
E3B_GAMMAS = [10.0 ** -k for k in range(1, 11)]
E3B_TOLS = (1e-8, 1e-12)


def section(name: str, method: str, r: float, initial: tuple[float, ...], tol: float, max_iter: int, stop: str) -> str:
    init = ", ".join(repr(x) for x in initial)
    return (
        f"[{name}]\nmethod = {method}\nr = {r!r}\ninitial = {init}\n"
        f"tol = {tol!r}\nmax_iter = {max_iter}\nstop = {stop}\n"
    )


def e2() -> list[str]:
    out = [f"# E2: {len(E2_GRID)} initial guesses u0 = k * 1e-4 at r = {E2_R}, stop = residual, tol = {E2_TOL}\n"
           f"# Newton from u0; secant from (u0, u0 + {E2_SECANT_H})\n"]
    for k, u0 in enumerate(E2_GRID):
        out.append(section(f"e2_newton_{k:04d}", "newton", E2_R, (u0,), E2_TOL, 100, "residual"))
        out.append(section(f"e2_secant_{k:04d}", "secant", E2_R, (u0, u0 + E2_SECANT_H), E2_TOL, 100, "residual"))
    return out


def e2h() -> list[str]:
    out = [f"# E2 check: secant (u0, u0 + h) for h in {E2H_LIST}, same grid and settings as E2\n"]
    for h in E2H_LIST:
        for k, u0 in enumerate(E2_GRID):
            out.append(section(f"e2h_secant_h{h:g}_{k:04d}", "secant", E2_R, (u0, u0 + h), E2_TOL, 100, "residual"))
    return out


def e3b() -> list[str]:
    out = ["# E3b: residual (R) vs step (S) for gamma = 1e-1..1e-10, tol in {1e-8, 1e-12}; starting points as in E1\n"]
    starts = {"bisection": BISECTION_BRACKET, "newton": (0.0,), "secant": (0.0, 0.1)}
    for tol in E3B_TOLS:
        for k, gamma in enumerate(E3B_GAMMAS, start=1):
            r = 1.0 - gamma
            for method, initial in starts.items():
                for stop in ("residual", "step"):
                    max_iter = 200 if method == "bisection" else 100
                    out.append(section(f"e3b_{method}_g1e-{k}_{stop}_{tol:g}", method, r, initial, tol, max_iter, stop))
    return out


def main() -> None:
    for name, build in (("e2", e2), ("e2h", e2h), ("e3b", e3b)):
        path = DATASETS / f"{name}.txt"
        path.write_text("\n".join(build()), encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
