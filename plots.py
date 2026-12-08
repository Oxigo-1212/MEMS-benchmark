"""Draw the report figures (Hình 2, 3, 4, 5, 7, 8) into results/figures/ (run main.py first).

Hình 1 (device sketch) and Hình 6 (sketch of g(u)) are drawn in TikZ inside the report.
"""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from objects import BenchmarkTest, Problem  # noqa: E402
from solver import run_test  # noqa: E402

RESULTS = Path("results")
FIGURES = RESULTS / "figures"
GAMMAS = [10.0 ** -k for k in range(1, 11)]
BLUE, ORANGE, GREEN, PURPLE, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#9a9893"
COLOR = {"bisection": BLUE, "newton": ORANGE, "secant": GREEN}
NAME = {"bisection": "Chia đôi", "newton": "Newton", "secant": "Dây cung"}
BRANCH_COLOR = {"stable": BLUE, "unstable": ORANGE, "outside_domain": PURPLE, "unresolved": GREY, "critical": "#000000"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
    "legend.frameon": False, "legend.fontsize": 8.5,
})


def load(stem: str) -> list[dict[str, str]]:
    with (RESULTS / f"{stem}.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)
    print(f"wrote {FIGURES / name}.pdf")


def real_roots(r: float) -> list[tuple[float, str]]:
    refs = Problem(r).reference_roots()
    out = [(float(refs[k]), k) for k in ("stable", "unstable", "critical") if refs[k] is not None]
    if refs["outside"] is not None:
        out.append((float(refs["outside"]), "outside_domain"))
    return sorted(out)


# --- Hình 2: f(u) and force directions at r = 0.75 -----------------------------------------


def fig_stability() -> None:
    p = Problem(0.75)
    roots = real_roots(0.75)
    us, uu = roots[0][0], roots[1][0]
    u = [0.82 * i / 599 for i in range(600)]
    f = [p.residual(x) for x in u]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.fill_between(u, 0, f, where=[v > 0 for v in f], color=BLUE, alpha=0.10)
    ax.fill_between(u, 0, f, where=[v < 0 for v in f], color=ORANGE, alpha=0.08)
    ax.axhline(0, color="#333333", lw=0.9)
    ax.plot(u, f, color=BLUE, lw=2.0)
    ax.axvline(1 / 3, color="#888888", ls="--", lw=0.8)
    ax.text(1 / 3 + 0.012, 0.056, r"$u = \frac{1}{3}$ ($f'=0$)", fontsize=8.5, color="#555555", va="top")
    ax.plot(us, 0, "o", color="#111111", ms=6.5, zorder=5)
    ax.plot(uu, 0, "o", mfc="white", mec="#111111", mew=1.6, ms=6.5, zorder=5)
    ax.annotate(rf"$u_s \approx {us:.3f}$" + "\n" + r"(ổn định, $f'>0$)", xy=(us, 0), xytext=(us - 0.02, 0.024),
                fontsize=8.5, ha="center", va="bottom", arrowprops=dict(arrowstyle="->", color="#333333", lw=0.8))
    ax.annotate(rf"$u_u \approx {uu:.3f}$" + "\n" + r"(không ổn định, $f'<0$)", xy=(uu, 0), xytext=(uu + 0.11, 0.024),
                fontsize=8.5, ha="center", va="bottom", arrowprops=dict(arrowstyle="->", color="#333333", lw=0.8))
    arrow = dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color=ORANGE, lw=2.0)
    ax.annotate("", xy=(us - 0.022, 0), xytext=(0.03, 0), arrowprops=arrow)
    ax.annotate("", xy=(us + 0.03, 0), xytext=(0.30, 0), arrowprops=arrow)
    ax.annotate("", xy=(0.37, 0), xytext=(uu - 0.03, 0), arrowprops=arrow)
    ax.annotate("", xy=(0.76, 0), xytext=(uu + 0.03, 0), arrowprops=arrow)
    ax.text(0.055, -0.027, r"$f<0$" + "\n" + r"kéo $\rightarrow$", fontsize=8, color="#b84414", ha="center", va="center")
    ax.text(0.35, 0.016, r"$f>0$, kéo $\leftarrow$", fontsize=8, color="#1a56a0", ha="center", va="center")
    ax.text(0.73, -0.024, r"$f<0$" + "\n" + r"kéo $\rightarrow$", fontsize=8, color="#b84414", ha="center", va="center")
    ax.set_xlim(0.0, 0.82)
    ax.set_ylim(-0.125, 0.062)
    ax.set_xlabel(r"Độ dịch chuyển chuẩn hóa $u = x/d$")
    ax.set_ylabel(r"$f(u) = u(1-u)^2 - \alpha$")
    ax.set_xticks([0.1 * k for k in range(9)])
    ax.set_yticks([-0.12, -0.08, -0.04, 0.0, 0.04])
    fig.tight_layout()
    save(fig, "on_dinh_f")


# --- Hình 3: roots versus r ------------------------------------------------------------------


def fig_roots_vs_r() -> None:
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    rs = [i / 400 for i in range(1, 400)]
    table = [dict((k, u) for u, k in real_roots(r)) for r in rs]
    ax.plot(rs + [1], [t["stable"] for t in table] + [1 / 3], color=BLUE, lw=1.8, label="$u_s$ - ổn định")
    ax.plot(rs + [1], [t["unstable"] for t in table] + [1 / 3], color=ORANGE, lw=1.5, ls="--", label="$u_u$ - không ổn định")
    ro = [1 + i / 100 for i in range(21)]
    ax.plot(rs + ro, [t["outside_domain"] for t in table] + [real_roots(r)[-1][0] for r in ro],
            color=PURPLE, lw=1.0, ls=":", label="$u>1$ - ngoài miền")
    ax.axvline(0.9, color=GREY, lw=0.7, ls=":")
    for u, kind in real_roots(0.9):
        ax.plot(0.9, u, "o", color="#222", ms=4, mfc="white" if kind == "unstable" else "#222")
    ax.text(0.885, 0.02, "$r=0.9$", ha="right", fontsize=7.5, color="#555")
    ax.plot(1, 1 / 3, "D", color="#000", ms=5)
    ax.annotate("pull-in\n$r=1,\\ u=1/3$", (1, 1 / 3), (1.015, 0.1), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.axhspan(1, 1.5, color="#f1f0ec", zorder=0)
    ax.axvspan(1, 1.2, color="#fbe9e1", zorder=0)
    ax.text(1.1, 0.6, "không có\ncân bằng\ntrong $[0,1)$", ha="center", fontsize=7.5, color="#a0441d")
    ax.set_xlim(0, 1.2)
    ax.set_ylim(0, 1.45)
    ax.set_xlabel(r"$r = (V/V_{PI})^2$")
    ax.set_ylabel("nghiệm $u$")
    ax.legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    save(fig, "nghiem_theo_r")


def _branch_labels_r09() -> dict[str, str]:
    roots = {kind: u for u, kind in real_roots(0.9)}
    return {
        "stable": f"ổn định $u_s = {roots['stable']:.3f}$",
        "unstable": f"không ổn định $u_u = {roots['unstable']:.3f}$",
        "outside_domain": rf"ngoài miền $u_{{\mathrm{{out}}}} = {roots['outside_domain']:.3f}$",
        "unresolved": "không hội tụ",
        "critical": "tới hạn",
    }


# --- Hình 4: E1 error history ----------------------------------------------------------------


def fig_e1_history() -> None:
    cases = {1e-4: ("-", "γ = 1e-4"), 1e-8: ("--", "γ = 1e-8"), 0.0: (":", "γ = 0 (r = 1)")}
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True)
    for ax, (method, initial) in zip(axes, (("newton", 0.0), ("secant", (0.0, 0.1)))):
        for gamma, (ls, label) in cases.items():
            r = 1.0 - gamma
            res = run_test(BenchmarkTest(f"hist_{method}_{gamma}", method, r, initial, 1e-12, 100, "step"))
            p = Problem(r)
            # res.history has length iterations + 1 (index 0 is the starting iterate, index n is iteration n).
            errors = [max(p.true_error(u), 1e-17) for u in res.history]
            ax.semilogy(range(len(errors)), errors, ls=ls, marker="o", ms=3, color=COLOR[method], label=label)
        for gamma in (1e-4, 1e-8):
            ax.axhline(2 / math.sqrt(27) * math.sqrt(gamma), color="#999", lw=0.7)
        ax.set_xlabel("vòng lặp n")
        ax.set_title(NAME[method], fontsize=10)
        ax.legend(fontsize=7.5)
    axes[0].set_ylabel(r"sai số $|u_n - u_s|$")
    save(fig, "e1_lich_su_sai_so")


# --- Hình 5: E2 starting point -> returned root ------------------------------------------------


def fig_e2_starting_points() -> None:
    rows = load("e2")
    ref = [u for u, _ in real_roots(0.9)]
    branch_label = _branch_labels_r09()
    annots = {  # interval labels: see "Phân bố nghiệm theo khoảng điểm đầu" in results/summary.md
        "newton": [(0.165, 0.275, "[0; 0.3333]", "stable", "center", "bottom"),
                   (0.32, 1.245, "[0.3334; 0.3447]", "outside_domain", "right", "top"),
                   (0.60, 0.52, "[0.3481; 0.8544]", "unstable", "center", "bottom"),
                   (0.84, 1.245, "[0.8558; 0.8600]", "outside_domain", "right", "top"),
                   (1.0, 0.275, "[0.8601; 0.9999]", "stable", "right", "bottom")],
        "secant": [(0.165, 0.275, "[0; 0.3353]", "stable", "center", "bottom"),
                   (0.60, 0.52, "[0.3363; 0.8625]", "unstable", "center", "bottom"),
                   (0.90, 0.275, "[0.8671; 0.9273]", "stable", "center", "bottom"),
                   (1.0, 0.445, "[0.9274; 0.9305]", "unstable", "right", "top"),
                   (1.0, 1.245, "[0.9310; 0.9999]", "outside_domain", "right", "top")],
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True)
    for ax, method in zip(axes, ("newton", "secant")):
        sel = [row for row in rows if row["method"] == method]
        for kind in BRANCH_COLOR:
            pts = [
                (float(row["initial"].strip("()").split(",")[0]), min(max(float(row["root"]), -0.2), 1.5))
                for row in sel
                if row["branch"] == kind and row["root"] != ""
            ]
            if pts:
                ax.scatter(*zip(*pts), s=0.6, lw=0, color=BRANCH_COLOR[kind], label=branch_label[kind], zorder=3, rasterized=True)
        for u in ref:
            ax.axhline(u, color="#b5b3ad", lw=0.8, ls="--")
        ax.axvline(1 / 3, color="#b5b3ad", lw=0.8)
        ax.text(1 / 3 - 0.02, 1.02, r"$\frac{1}{3}$", color="#7a7872", fontsize=8, ha="right", va="center")
        for x, y, txt, kind, ha, va in annots[method]:
            ax.text(x, y, txt, color=BRANCH_COLOR[kind], fontsize=7.5, fontweight="bold", ha=ha, va=va)
        ax.set_xlabel("điểm đầu $u_0$" + ("" if method == "newton" else "  (cặp $u_0$, $u_0$+0.01)"))
        ax.set_title(NAME[method], fontsize=10)
    axes[0].set_ylim(0.16, 1.40)
    axes[0].set_ylabel("nghiệm trả về")
    axes[1].legend(loc="center left", bbox_to_anchor=(0.37, 0.72), fontsize=7.5, markerscale=12,
                   frameon=True, facecolor="white", framealpha=0.95, edgecolor="#dddddd")
    save(fig, "e2_diem_dau")


# --- Hình 7: first two steps of Newton and secant (h = 0.001) from u0 = 0.94 -------------------


def fig_e2_example_094() -> None:
    p = Problem(0.9)
    nw = list(run_test(BenchmarkTest("nw094", "newton", 0.9, 0.94, 1e-12, 100, "residual")).history)
    sc = [0.94] + list(run_test(BenchmarkTest("sc094", "secant", 0.9, (0.94, 0.941), 1e-12, 100, "residual")).history)
    f = p.residual
    c1, c2, cl = "#c2185b", "#2e8b57", "#b5b3ad"
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True)
    us = [-0.45 + 1.9 * i / 600 for i in range(601)]
    for ax in axes:
        ax.plot(us, [f(u) for u in us], color="#444", lw=1.3, zorder=2)
        ax.axhline(0, color="#888", lw=0.8)
        for (u, k), name in zip(real_roots(0.9), ("$u_s$", "$u_u$", r"$u_{\mathrm{out}}$")):
            ax.plot(u, 0, "o", color=BRANCH_COLOR[k], ms=5, zorder=5)
            if not (ax is axes[1] and k == "outside_domain"):
                ax.text(u, 0.03, name, fontsize=8.5, color=BRANCH_COLOR[k], ha="center", va="bottom")
        ax.set_xlim(-0.45, 1.45)
        ax.set_ylim(-0.62, 0.16)
        ax.set_xlabel("$u$")
    axes[0].set_ylabel("$f(u)$")

    ax = axes[0]  # Newton: tangent at u_n meets the axis at u_{n+1}
    for n in range(4):
        a, b = nw[n], nw[n + 1]
        col = c1 if n == 0 else c2 if n == 1 else cl
        ax.plot([a, a], [0, f(a)], ls=":", color=col, lw=1)
        ax.plot([a, b], [f(a), 0], color=col, lw=1.6 if n < 2 else 1, label=f"bước {n + 1}" if n < 2 else None)
    ax.text(0.94, 0.03, "$u_0=0.94$", fontsize=8, ha="center", va="bottom")
    ax.text(nw[1] - 0.03, 0.03, f"$u_1={nw[1]:.3f}$", fontsize=8, ha="left", va="bottom", color=c1)
    ax.set_title("Newton: tiếp tuyến tại $u_1$, về $u_s$", fontsize=9.5)
    ax.legend(loc="lower right", fontsize=8)

    ax = axes[1]  # secant: chord through the two latest points
    for (a, b, c), col, lab in zip([(sc[0], sc[1], sc[2]), (sc[2], sc[1], sc[3])], (c1, c2), ("bước 1", "bước 2")):
        ax.plot([a, a], [0, f(a)], ls=":", color=col, lw=1)
        lo, hi = min(a, b, c), max(a, b, c)
        slope = (f(a) - f(b)) / (a - b)
        ax.plot([lo, hi], [f(a) + slope * (lo - a), f(a) + slope * (hi - a)], color=col, lw=1.6, label=lab)
    ax.plot(sc[1], f(sc[1]), "s", color=c2, ms=5, zorder=6)
    ax.annotate("điểm cũ $0.941$", (sc[1], f(sc[1])), xytext=(0.62, -0.33), fontsize=8, color=c2,
                arrowprops=dict(arrowstyle="->", color=c2, lw=0.8))
    ax.text(0.58, 0.03, "$(u_0;u_1)=(0.94;\\,0.941)$", fontsize=8, ha="left", va="bottom")
    ax.text(sc[2] - 0.03, 0.03, f"$u_2={sc[2]:.3f}$", fontsize=8, ha="left", va="bottom", color=c1)
    ax.text(1.43, 0.09, f"$u_3={sc[3]:.3f}\\approx u_{{\\mathrm{{out}}}}$", fontsize=8, ha="right", va="bottom", color=c2)
    ax.set_title("Dây cung ($h=0.001$): cát tuyến nối với điểm cũ, về $u_{\\mathrm{out}}$", fontsize=9.5)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "e2_vi_du_094")


# --- Hình 8: E3b -------------------------------------------------------------------------------


def fig_e3b() -> None:
    rows = load("e3b")
    xs = [math.log10(1 / g) for g in GAMMAS]

    def sel(method: str, tau: float, stop: str) -> list[dict[str, str]]:
        matched = [row for row in rows if row["method"] == method and float(row["tol"]) == tau and row["stop"] == stop]
        return sorted(matched, key=lambda row: float(row["gamma"]), reverse=True)

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.8, 3.8))
    tau = 1e-8
    bounds = [tau / Problem(1.0 - g).derivative(Problem(1.0 - g).solve()) for g in GAMMAS]
    a.semilogy(xs, bounds, color="#111", lw=1.3, label=r"cận $\tau/f'(u_s)$")
    a.semilogy(xs, [tau] * len(xs), color="#333", lw=1.6, ls=":", label=r"ngưỡng $\tau$")
    for m in COLOR:
        a.semilogy(xs, [max(float(row["abs_error"]), 1e-17) for row in sel(m, tau, "residual")], "o-",
                   color=COLOR[m], lw=1.5, ms=3.8, label=f"{NAME[m]} (R)")
    a.set_xlabel(r"$\log_{10}(1/\gamma)$")
    a.set_ylabel("sai số thực tế khi dừng")
    a.set_title(r"(a) Sai số khi dừng theo (R), $\tau=10^{-8}$", fontsize=9.5)
    a.legend(fontsize=7.2, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, columnspacing=0.9, handlelength=2.0)
    tau = 1e-12
    for m in COLOR:
        for stop, ls in (("residual", "-"), ("step", "--")):
            b.plot(xs, [int(row["iterations"]) for row in sel(m, tau, stop)], ls, marker="o" if stop == "residual" else "s",
                   color=COLOR[m], lw=1.6, ms=3.8, label=f"{NAME[m]} ({'R' if stop == 'residual' else 'S'})")
    b.set_xlabel(r"$\log_{10}(1/\gamma)$")
    b.set_ylabel("số bước lặp")
    b.set_title(r"(b) Số bước lặp, $\tau=10^{-12}$", fontsize=9.5)
    b.legend(fontsize=7.2, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, columnspacing=0.9, handlelength=2.0)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.28)
    save(fig, "e3b_phan_du_theo_delta")


def main() -> None:
    fig_stability()
    fig_roots_vs_r()
    fig_e1_history()
    fig_e2_starting_points()
    fig_e2_example_094()
    fig_e3b()


if __name__ == "__main__":
    main()
