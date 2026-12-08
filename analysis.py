"""Rebuild every table and number of the report from results/*.csv (run main.py first).

Writes results/summary.md. Extra computations that are not plain benchmark runs
(high-precision rerun, Newton boundaries a1/a2, Newton traces) reuse the same method
generators and run_test, so they follow exactly the same conventions.
"""

import csv
import math
import re
from collections import Counter
from pathlib import Path

from mpmath import mp

from methods import bisection, newton, secant
from objects import BenchmarkTest, Problem
from solver import run_test

RESULTS = Path("results")
GAMMAS = [10.0 ** -k for k in range(1, 11)]
PHI = (1.0 + math.sqrt(5.0)) / 2.0
LABELS = {"stable": "u_s", "unstable": "u_u", "outside_domain": "u_out", "critical": "1/3", "unresolved": "không hội tụ"}


def load(stem: str) -> list[dict[str, str]]:
    with (RESULTS / f"{stem}.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def sci(x: str | float | None, digits: int = 1) -> str:
    if x is None or x == "":
        return "-"
    x = float(x)
    return "0" if x == 0.0 else f"{abs(x):.{digits}e}"


def fprime_at_stable(r: float) -> float:
    p = Problem(r)
    return p.derivative(p.solve())


# --- E1 ----------------------------------------------------------------------------------


def e1() -> list[str]:
    rows = {row["name"]: row for row in load("e1")}

    def cell(name: str) -> str:
        row = rows[name]
        n = int(row["iterations"])
        cost = int(row["f_evals"]) + int(row["df_evals"])
        return f"{n} ({cost})"

    def err(name: str) -> str:
        row = rows[name]
        return sci(row["abs_error"]) if row["status"] in ("converged", "zero_denominator") else "-"

    out = ["## E1 - Bảng 2 (dừng theo (S), tau = 1e-12)", "",
           "Số trong ngoặc là chi phí f + f'. Cột hiệu = |u_n - u_{n-1}| lúc dừng.", "",
           "| gamma | f'(u_s) | Chia đôi | Newton n | Newton hiệu | Newton |f| | Newton sai số "
           "| Dây cung n | Dây cung hiệu | Dây cung |f| | Dây cung sai số |",
           "| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |"]
    for k in range(1, 11):
        g = f"g1e-{k}"
        n, s = rows[f"e1_newton_{g}"], rows[f"e1_secant_{g}"]
        out.append(f"| 1e-{k} | {fprime_at_stable(float(n['r'])):.3g} | {cell(f'e1_bisection_{g}')} "
                   f"| {cell(f'e1_newton_{g}')} | {sci(n['last_step'])} | {sci(n['residual'])} | {err(f'e1_newton_{g}')} "
                   f"| {cell(f'e1_secant_{g}')} | {sci(s['last_step'])} | {sci(s['residual'])} | {err(f'e1_secant_{g}')} |")
    for tag, nn, ss in (("r = 1", "e1_newton_r1", "e1_secant_r1"), ("r = 1.01", "e1_newton_r1.01_100", "e1_secant_r1.01_100")):
        n, s = rows[nn], rows[ss]
        n_cell = cell(nn) if n["status"] == "converged" else f"{cell(nn)} {n['status']}"
        s_cell = cell(ss) if s["status"] == "converged" else f"{cell(ss)} {s['status']}"
        out.append(f"| {tag} | - | - | {n_cell} | {sci(n['last_step'])} | {sci(n['residual'])} | {err(nn) if tag == 'r = 1' else '-'} "
                   f"| {s_cell} | {sci(s['last_step'])} | {sci(s['residual'])} | {err(ss) if tag == 'r = 1' else '-'} |")
    # f' at the float64 left root at r = 1 (footnote of Table 2)
    left = float(Problem(1.0).float64_left_root_at_pull_in())
    out += ["", f"f'(u*) tại nghiệm trái của bài toán float64 (r = 1): {Problem(1.0).derivative(left):.2g}"]

    # step increase per decade, gamma = 1e-1 .. 1e-8
    def n_of(method: str, k: int) -> int:
        return int(rows[f"e1_{method}_g1e-{k}"]["iterations"])

    out += ["", "Số bước tăng thêm mỗi khi gamma giảm 10 lần, từ gamma = 1e-1 tới 1e-8:"]
    for method, theory in (("newton", 0.5 * math.log2(10)), ("secant", 0.5 * math.log(10) / math.log(PHI))):
        a, b = n_of(method, 1), n_of(method, 8)
        out.append(f"- {method}: {a} -> {b}, trung bình {(b - a) / 7:.2f} (dự đoán {theory:.2f})")
    out.append(f"- bisection: số bước theo công thức ceil(log2(1/(3 tau))) = {math.ceil(math.log2(1 / (3 * 1e-12)))}")

    below = [row for row in rows.values() if float(row["r"]) < 1.0]
    out.append(f"- số lần chạy dưới ngưỡng về đúng u_s: {sum(row['branch'] == 'stable' for row in below)}/{len(below)}")

    # cost threshold theta: Newton cheaper iff theta < (n_D + 1 - n_N) / n_N
    thetas = {k: (n_of("secant", k) + 1 - n_of("newton", k)) / n_of("newton", k) for k in range(1, 11)}
    for last in (8, 10):
        sel = {k: v for k, v in thetas.items() if k <= last}
        lo, hi = min(sel, key=sel.get), max(sel, key=sel.get)
        out.append(f"- ngưỡng theta = (n_D + 1 - n_N) / n_N, gamma = 1e-1..1e-{last}: "
                   f"từ {sel[lo]:.2f} (gamma = 1e-{lo}) đến {sel[hi]:.2f} (gamma = 1e-{hi})")

    # r = 1.01 with 1000 iterations
    for name in ("e1_newton_r1.01_1000", "e1_secant_r1.01_1000"):
        row = rows[name]
        out.append(f"- {name}: {row['status']} sau {row['iterations']} bước, u = {float(row['root']):.4f}")
    out += ["", *high_precision_rerun()]
    return out


def high_precision_rerun() -> list[str]:
    """Run the same Newton/secant generators with f evaluated in 50 significant digits."""
    out = ["Chạy lại với độ chính xác cao (50 chữ số có nghĩa), dừng theo (S), tau = 1e-12:", ""]
    for k in (9, 10):
        r = 1.0 - 10.0 ** -k
        with mp.workdps(50):
            alpha = mp.mpf(Problem(r).alpha)  # exactly the float64 alpha the benchmark uses

            def f(u):
                return u * (1 - u) ** 2 - alpha

            def df(u):
                return (1 - u) * (1 - 3 * u)

            counts = {}
            for name, gen in (("newton", newton(0.0, f, df)), ("secant", secant((0.0, 0.1), f, df))):
                n = 0
                for _u, _fu, step in gen:
                    if step is None:
                        continue
                    n += 1
                    if step <= 1e-12 or n >= 100:
                        break
                counts[name] = n
        out.append(f"- gamma = 1e-{k}: Newton {counts['newton']} bước, dây cung {counts['secant']} bước")
    return out


# --- E2 ----------------------------------------------------------------------------------


def segments(rows: list[dict[str, str]]) -> list[tuple[float, float, str]]:
    segs: list[list] = []
    for row in rows:
        u0 = float(row["initial"].strip("()").split(",")[0])
        label = row["branch"] if row["status"] == "converged" else "unresolved"
        if segs and segs[-1][2] == label:
            segs[-1][1] = u0
        else:
            segs.append([u0, u0, label])
    return [tuple(s) for s in segs]


def iteration_map_boundaries(r: float = 0.9) -> tuple[float, float]:
    """a1: g(a1) = 1 on (1/3, u_u); a2: g(a2) = 1/3 on (2/3, 1), with g(u) = u - f(u)/f'(u).

    Solved with the same bisection generator, stopping when the half-width <= 1e-12.
    """
    p = Problem(r)

    def g(u: float) -> float:
        return u - p.residual(u) / p.derivative(u)

    u_u = float(p.reference_roots()["unstable"])
    found = []
    for level, bracket in ((1.0, (1.0 / 3.0 + 1e-9, u_u)), (1.0 / 3.0, (2.0 / 3.0, 1.0 - 1e-9))):
        root = None
        for c, _gc, half_width in bisection(bracket, lambda u, lv=level: g(u) - lv, p.derivative):
            root = c
            if half_width is not None and half_width <= 1e-12:
                break
        found.append(root)
    return found[0], found[1]


def e2() -> list[str]:
    rows = load("e2")
    out = ["## E2 - Bảng 3 (r = 0.9, 10 000 điểm đầu, dừng theo (R), tau = 1e-12)", "",
           "| | Báo hội tụ | Về u_s | Về u_u | Về u_out | Kiểm tra ổn định phát hiện | Loại nhầm |",
           "| :-- | :-: | :-: | :-: | :-: | :-: | :-: |"]
    for method in ("newton", "secant"):
        sel = [row for row in rows if row["method"] == method]
        n = len(sel)
        c = Counter(row["branch"] for row in sel)
        conv = sum(row["status"] == "converged" for row in sel)
        detected = sum(row["post_check"] == "False" for row in sel)
        false_reject = sum(row["branch"] == "stable" and row["post_check"] == "False" for row in sel)
        missed = sum(row["branch"] != "stable" and row["post_check"] == "True" for row in sel)
        pct = lambda k: f"{100 * c.get(k, 0) / n:.2f}%"  # noqa: E731
        out.append(f"| {method} | {100 * conv / n:.0f}% | {pct('stable')} | {pct('unstable')} | {pct('outside_domain')} "
                   f"| {100 * detected / n:.2f}% | {false_reject} (bỏ sót: {missed}) |")
    out += ["", "Phân bố nghiệm theo khoảng điểm đầu (Hình 5):"]
    for method in ("newton", "secant"):
        sel = [row for row in rows if row["method"] == method]
        segs = "; ".join(f"[{a:.4f}; {b:.4f}] -> {LABELS[k]}" for a, b, k in segments(sel))
        out.append(f"- {method}: {segs}")
    a1, a2 = iteration_map_boundaries()
    out += ["", f"Ranh giới từ hàm lặp Newton g(u) tại r = 0.9: a1 = {a1:.6f}, a2 = {a2:.6f}", "", *e2_traces(), "", *e2_secant_h()]
    return out


def e2_traces() -> list[str]:
    out = ["Bảng 4 - Dãy lặp Newton (r = 0.9, dừng theo (R)):", "",
           "| u0 | f'(u0) | u1 | u2 | u3 | Số bước | Nghiệm tìm được |", "| :-: | :-: | :-: | :-: | :-: | :-: | :-- |"]
    p = Problem(0.9)
    for u0 in (0.0, 0.32, 0.333, 0.334, 0.34, 0.5, 0.85, 0.86, 0.87, 0.95):
        res = run_test(BenchmarkTest(f"trace_{u0}", "newton", 0.9, u0, 1e-12, 100, "residual"))
        h = res.history
        out.append(f"| {u0:g} | {p.derivative(u0):.3g} | {h[1]:.5g} | {h[2]:.4g} | {h[3]:.4g} | {res.iterations} | {LABELS[res.branch]} |")
    return out


def e2_secant_h() -> list[str]:
    rows = load("e2h")
    out = ["Bảng 5 - Dây cung với cặp (u0, u0 + h), cùng lưới:", "",
           "| h | -> u_s | -> u_u | -> u_out | không hội tụ |", "| :-- | :-: | :-: | :-: | :-: |"]
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        match = re.match(r"e2h_secant_h([^_]+)_", row["name"])
        if match is None:
            raise ValueError(f"Unexpected e2h row name format: {row['name']!r}")
        groups.setdefault(match.group(1), []).append(row)
    for h, sel in groups.items():
        # a run that did not converge counts as "không hội tụ" even if it stopped outside [0, 1)
        c = Counter(row["branch"] if row["status"] == "converged" else "unresolved" for row in sel)
        n = len(sel)
        out.append(f"| {h} | " + " | ".join(f"{100 * c.get(k, 0) / n:.2f}%" for k in ("stable", "unstable", "outside_domain", "unresolved")) + " |")
    return out


# --- E3, E3b -----------------------------------------------------------------------------


def e3() -> list[str]:
    rows = {row["name"]: row for row in load("e3")}
    taus = ("1e-4", "1e-6", "1e-8", "1e-10", "1e-12")

    def cell(name: str) -> str:
        row = rows[name]
        mark = "*" if row["status"] != "converged" else ""
        return f"{sci(row['abs_error'])}{mark} ({row['iterations']})"

    bound = 1e0 / fprime_at_stable(0.9)
    out = ["## E3 - Bảng 6 (chia đôi, r = 0.9)", "",
           "| tau | (R) sai số (n) | tỉ số với tau/f'(u_s) | (S) sai số (n) | tỉ số với tau |", "| :-- | :-: | :-: | :-: | :-: |"]
    for t in taus:
        r_, s_ = rows[f"e3_bisection_r0.9_residual_{t}"], rows[f"e3_bisection_r0.9_step_{t}"]
        tau = float(t)
        out.append(f"| {t} | {cell(r_['name'])} | {float(r_['abs_error']) / (tau * bound):.2g} | {cell(s_['name'])} | {float(s_['abs_error']) / tau:.2g} |")
    out += ["", "## E3 - Bảng 7 (Newton và dây cung; * = dừng vì mẫu số bằng 0)", "",
            "| tau | r | Newton (R) | Newton (S) | Dây cung (R) | Dây cung (S) |", "| :-- | :-- | :-: | :-: | :-: | :-: |"]
    for t in taus:
        for r in ("0.9", "1"):
            out.append(f"| {t} | {r} | " + " | ".join(cell(f"e3_{m}_r{r}_{s}_{t}") for m in ("newton", "secant") for s in ("residual", "step")) + " |")
    out += ["", "Tại r = 1, sai số (R) chia cho sqrt(tau):"]
    for m in ("newton", "secant"):
        ratios = [float(rows[f"e3_{m}_r1_residual_{t}"]["abs_error"]) / math.sqrt(float(t)) for t in taus]
        out.append(f"- {m}: " + ", ".join(f"{x:.2f}" for x in ratios))
    return out


def e3b() -> list[str]:
    rows = load("e3b")
    out = ["## E3b (Hình 8)", ""]
    for tau in ("1e-08", "1e-12"):
        sel = [row for row in rows if row["stop"] == "residual" and f"{float(row['tol']):.0e}" == tau]
        viol = [row for row in sel if float(row["abs_error"]) > float(row["tol"]) / fprime_at_stable(float(row["r"]))]
        out.append(f"- tau = {tau}: {len(viol)}/{len(sel)} lần dừng theo (R) có sai số vượt cận tau/f'(u_s)")
    tau8 = [row for row in rows if row["stop"] == "residual" and float(row["tol"]) == 1e-8]
    out.append(f"- tau = 1e-8, (R): sai số lớn nhất {max(float(row['abs_error']) for row in tau8):.1e}")
    for method in ("bisection", "newton", "secant"):
        for stop in ("residual", "step"):
            matched = sorted(
                (row for row in rows if row["method"] == method and row["stop"] == stop and float(row["tol"]) == 1e-12),
                key=lambda row: float(row["gamma"]),
                reverse=True,
            )
            n = [int(row["iterations"]) for row in matched]
            out.append(f"- tau = 1e-12, {method} ({'R' if stop == 'residual' else 'S'}): {n[0]} -> {n[-1]} bước "
                       f"(trung bình {(n[-1] - n[0]) / 9:+.2f} mỗi khi gamma giảm 10 lần)")
    return out


def main() -> None:
    text = "\n".join(["# Bảng và số liệu của báo cáo (sinh tự động bởi analysis.py)", "",
                      *e1(), "", *e2(), "", *e3(), "", *e3b()]) + "\n"
    (RESULTS / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
