"""The three figures of manuscript v2 (docs/manuscript/manuscript_v2.tex), in the ICML 2026 layout.

ICML asks for no titles inside the graphic (the caption below does that job), fonts that match the
10 pt Times text, and no Type-3 fonts: panels are labelled (a), (b), ... underneath, text is Times
New Roman embedded as TrueType, and widths are the ICML text width (6.75 in), or one column (3.25 in)
for Figure 1. Every quantity drawn carries its uncertainty, and the script prints the statistics the
captions quote.

Significance follows the manuscript's one rule: |z| > 1.96 with z = estimate / bootstrap sd, and
intervals of DiD estimates are estimate +- 1.96 sd.

Figure 1, the design: each model's expected mean score on the benchmark and the counterpart (Eq. 2),
the difference within each model, which removes its overall level, and the difference between the models,
which removes the difference between the texts (Eqs. 3 and 4). It draws no data.

Figure 2, GSM8K: each combination's length-balanced z on the grid of core metrics x weightings, (a) GSM8K
test vs GSM1k (where they were selected) and (b) GSM8K train vs GSM1k (training questions the selection never
saw, same GSM1k). Colors step at |z| = 1.96 and at the critical values of Benjamini-Hochberg and max-T (from
results/multiplicity_summary.csv, written by scripts/run_multiplicity.py); in (b) the same steps are only a scale.

Figure 3, SWE-bench Verified against the fresh counterpart, four lab-server models: (a) the gold-patch
DiD estimate for cross-entropy x uniform on the perplexity-ratio scale, exp(estimate), and the reference's
own ratio, with 95% intervals; (b) the file-localization accuracy gap with its 95% bootstrap interval.
Reads what
scripts/run_swebench_did.py and scripts/run_localization.py write to results/api_runs/.

v1 of the manuscript (manuscript.tex) is frozen with the figure files it was built with. Earlier versions of
the GSM8K and SWE-bench figures, and the code that draws them, are in docs/manuscript/archive/.

    .venv-plot/bin/python scripts/plot_manuscript_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import colors  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

Z95 = 1.959964
RES, API = ROOT / "results", ROOT / "results" / "api_runs"
OUT = ROOT / "docs" / "manuscript"
TARGET = "K2-Horizon-0.9B"
MODELS = ["glm-5.3", "kimi-k3.1-pro", "qwen36-35b-a3b", "k2-horizon-mova"]
BLUE, GRAY = "#1f77b4", "#7f7f7f"  # matplotlib's default cycle
METRICS = [("cross_entropy", "Cross-entropy"), ("top1_miss", "Top-1 miss"), ("top2_miss", "Top-2 miss"),
           ("top3_miss", "Top-3 miss"), ("top5_miss", "Top-5 miss"), ("entropy", "Entropy"), ("rank", "Rank"),
           ("one_minus_rr", "1 $-$ recip. rank"), ("margin", "Margin"), ("wrong_conf", "Wrong-confidence"),
           ("minkpp_score", "Min-K%++ score")]
WEIGHTS = [("uniform", "Uniform"), ("probability", "$p$"), ("expert_disagreement", "$1-p$"), ("entropy", "$H$"),
           ("inverse_entropy", "$1-H$"), ("frequency", "freq"), ("inverse_frequency", "$1-$freq"),
           ("gaussian_nll", "Gaussian"), ("min_k_pp_10", "Lowest 10%")]
# ColorBrewer RdBu, 7 classes: red toward exposure, blue against, white where |z| <= 1.96
STEPS = colors.ListedColormap(["#b2182b", "#ef8a62", "#fddbc7", "#f7f7f7", "#d1e5f0", "#67a9cf", "#2166ac"])
STEPS.set_bad("0.85")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": True, "legend.framealpha": 1,
    "legend.edgecolor": "0.8", "legend.fancybox": False, "pdf.fonttype": 42,
    "errorbar.capsize": 2,
})


def grid(ax, axis: str = "both") -> None:
    ax.grid(axis=axis, color="0.88", lw=0.5)
    ax.set_axisbelow(True)


def panel(ax, label: str, y: float) -> None:
    ax.text(0.5, y, label, transform=ax.transAxes, ha="center", va="top", fontsize=9)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return float(pd.Series(x).rank().corr(pd.Series(y).rank()))


def figure_gsm8k() -> None:
    g = pd.read_csv(RES / "proxy_grid_summary.csv").set_index("combo")[f"z__{TARGET}"]
    t = pd.read_csv(RES / "train_grid_summary.csv")
    t = t[t.comparison == "GSM8K train vs GSM1k"].set_index("combo")["matched_z"]
    crit = pd.read_csv(RES / "multiplicity_summary.csv").set_index("method").critical_abs_z
    bh, maxt = crit["Benjamini-Hochberg"], crit["max-T (Westfall-Young)"]

    def cells(s: pd.Series) -> np.ndarray:  # core metrics x weightings, NaN where undefined
        return np.array([[s.get(f"{m}__{w}", np.nan) for w, _ in WEIGHTS] for m, _ in METRICS], dtype=float)

    def tiers(v: np.ndarray) -> np.ndarray:  # -3..3: |z| > 1.96, then the BH and max-T critical values
        a = np.nan_to_num(np.abs(v))
        k = np.where(a >= maxt, 3, np.where(a >= bh, 2, np.where(a > Z95, 1, 0)))
        return np.where(np.isnan(v), np.nan, np.sign(v) * k)

    z, zt = cells(g), cells(t)
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.8), sharey=True, gridspec_kw={"wspace": 0.05})
    for ax, v, label, marks in ((axes[0], z, "(a)", True), (axes[1], zt, "(b)", False)):
        im = ax.imshow(tiers(v), cmap=STEPS, norm=colors.BoundaryNorm(np.arange(-3.5, 4.5), STEPS.N), aspect="auto")
        for (i, j), x in np.ndenumerate(v):
            s = "–" if np.isnan(x) else "0.0" if round(x, 1) == 0 else f"{x:+.1f}".replace("-", "−")
            bold = marks and abs(x) >= bh  # (a) only: the corrections were made for the selection comparison
            ax.text(j, i, s + ("†" if bold and abs(x) >= maxt else ""), ha="center", va="center", fontsize=6.3,
                    fontweight="bold" if bold else "normal", color="white" if abs(x) >= maxt else "black")
        ax.set_xticks(range(len(WEIGHTS)), [w for _, w in WEIGHTS], rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(METRICS)), [m for _, m in METRICS])
        ax.set_xticks(np.arange(-0.5, len(WEIGHTS)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(METRICS)), minor=True)
        ax.grid(which="minor", color="white", lw=0.6)
        ax.tick_params(which="both", length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        panel(ax, label, -0.27)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.015)
    edges, names = [-maxt, -bh, -Z95, Z95, bh, maxt], ["max-$T$", "BH", "", "", "BH", "max-$T$"]
    cb.set_ticks(np.arange(-2.5, 3.0), labels=[f"{e:+.2f}".replace("-", "−") + f" {n}".rstrip() for e, n in zip(edges, names)])
    cb.set_label("$z$ (negative: toward exposure)", fontsize=7.5)
    cb.ax.tick_params(labelsize=6.5, length=2)

    zn, ztn = np.nan_to_num(z), np.nan_to_num(zt)  # an undefined cell counts as not significant
    toward, against = zn < -Z95, zn > Z95
    both = ~np.isnan(z) & ~np.isnan(zt)
    print(f"Figure 2: {toward.sum()} toward and {against.sum()} against exposure with |z| > 1.96, "
          f"{(np.abs(zn) >= bh).sum()} BH, {(np.abs(zn) >= maxt).sum()} max-T; again on train, "
          f"{(toward & (ztn < -Z95)).sum()} of the {toward.sum()} and {(against & (ztn > Z95)).sum()} of the "
          f"{against.sum()}; Spearman(test z, train z) over {both.sum()} = {spearman(z[both], zt[both]):.2f}; "
          f"undefined cells {np.isnan(z).sum()} (a), {np.isnan(zt).sum()} (b)")
    save(fig, "fig_gsm8k_v2")


def did(model: str, measurement: str) -> tuple[pd.Series, pd.DataFrame]:
    stem = API / f"{model}__{measurement}__did_vs_TRI-ML_DCLM-1B"
    return pd.read_csv(f"{stem}.csv").set_index("combo"), pd.read_csv(f"{stem}__per_item.csv")


def figure_swebench() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 1.95), sharey=True, gridspec_kw={"wspace": 0.12})
    y = np.arange(len(MODELS))

    # (a) gold patch, cross-entropy on the perplexity-ratio scale: exp of the DiD estimate (the target's
    # Verified / counterpart ratio over the reference's) and of the reference's own gap, each with
    # exp(estimate +- 1.96 sd), sd = estimate / z
    print("Figure 3a, gold patch, cross-entropy x uniform, exp(DiD) [95% CI] / reference's ratio [95% CI]:")
    est = []
    for mdl in MODELS:
        r = did(mdl, "swebench_verified_patch")[0].loc["cross_entropy__uniform"]
        assert np.isclose(r.DiD_A, r.DiD_B)  # cross-entropy does not depend on the tail assumption
        est.append([[r.DiD_A, r.DiD_A / r.z_A], [r.R_term, r.R_term / r.R_term_z]])
    e = np.array(est)  # (model, DiD or reference, estimate or sd)
    ratio, lo, hi = np.exp(e[..., 0]), np.exp(e[..., 0] - Z95 * e[..., 1]), np.exp(e[..., 0] + Z95 * e[..., 1])
    for mdl, r_, l_, h_ in zip(MODELS, ratio, lo, hi):
        print(f"  {mdl:16s} {r_[0]:.3f} [{l_[0]:.3f}, {h_[0]:.3f}] / {r_[1]:.3f} [{l_[1]:.3f}, {h_[1]:.3f}]")
    a.errorbar(ratio[:, 0], y - 0.14, xerr=[ratio[:, 0] - lo[:, 0], hi[:, 0] - ratio[:, 0]], fmt="o", ms=3.8,
               color=BLUE, label="Target vs. reference (DiD)", ecolor=BLUE, elinewidth=0.8, capthick=0.8)
    a.errorbar(ratio[:, 1], y + 0.14, xerr=[ratio[:, 1] - lo[:, 1], hi[:, 1] - ratio[:, 1]], fmt="o", ms=3.4,
               color=GRAY, mfc="white", mew=0.8, label="Reference alone (DCLM-1B)", ecolor=GRAY, elinewidth=0.8,
               capthick=0.8)
    a.axvline(1, color="0.4", lw=0.6, ls="--")  # no difference, dashed in both panels
    a.set_xscale("log")
    a.set_xlim(0.62, 1.16)
    a.set_xticks([0.7, 0.8, 0.9, 1.0, 1.1], ["0.7", "0.8", "0.9", "1", "1.1"])
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xlabel("Perplexity ratio, Verified / counterpart")
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, handlelength=1.0, handletextpad=0.4,
             columnspacing=0.8, borderpad=0.3)
    a.set_yticks(y, MODELS)
    a.invert_yaxis()
    grid(a, "x")
    panel(a, "(a)", -0.31)

    # (b) file localization: accuracy gap with its 95% bootstrap interval
    loc = pd.read_csv(API / "localization_summary.csv").set_index("model").loc[MODELS]
    diff = 100 * loc.all_diff.to_numpy()
    err = np.vstack([diff - 100 * loc.all_ci_low.to_numpy(), 100 * loc.all_ci_high.to_numpy() - diff])
    b.errorbar(diff, y, xerr=err, fmt="o", ms=3.8, color=BLUE, ecolor=BLUE, elinewidth=0.8, capthick=0.8)
    b.axvline(0, color="0.4", lw=0.6, ls="--")
    b.set_xlim(-15, 30)
    b.set_xlabel("Accuracy gap, Verified $-$ counterpart (points)")
    grid(b, "x")
    panel(b, "(b)", -0.31)
    b.tick_params(axis="y", length=0)
    save(fig, "fig_swebench_v2")


def figure_overview() -> None:
    # Drawn in points, one ICML column wide: each model's expected mean score on each set (Eq. 2), the difference
    # within a model and the difference between models (Eqs. 3 and 4).
    W, H = 234.0, 94.0
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.axis("off")
    ren = fig.canvas.get_renderer()
    red, dark, faint = "#b2182b", "0.3", "0.45"  # red marks exposure, as in Figure 2

    def formula(x: float, y: float, parts: list[tuple[str, str]], centre: bool = True) -> float:
        # one formula in colored pieces, centred on x or starting at x; returns its left edge
        ts = [ax.text(0, y, s, color=c, fontsize=7, va="baseline") for s, c in parts]
        ws = [t.get_window_extent(ren).width * 72 / fig.dpi for t in ts]
        left = x - sum(ws) / 2 if centre else x
        for t, w in zip(ts, ws):
            t.set_x(left)
            left += w
        return left - sum(ws)

    half, yh, yb, yc, yd, yk, yf = 33.0, 84.0, 69.0, 55.0, 37.0, 25.0, 9.0
    xs = {"T": 118.0, "R": 192.0}
    for m, name, color, tint in (("T", "Target $T$", BLUE, "#eaf2f9"), ("R", "Reference $R$", dark, "#f2f2f2")):
        x = xs[m]
        ax.add_patch(FancyBboxPatch((x - half, yd - 6), 2 * half, yh + 9 - (yd - 6),
                                    boxstyle="round,pad=0,rounding_size=3", fc=tint, ec="none"))
        ax.text(x, yh, name, ha="center", va="baseline", fontsize=7.5, color=color, fontweight="bold")
        left = formula(x, yb, [(rf"$\alpha_{m}$", faint), (rf"$\:+\:\beta_{m}^{{\top}}\bar{{f}}_b\:+\:$", "k"), (rf"$\theta_{m}$", red)])
        formula(left, yc, [(rf"$\alpha_{m}$", faint), (rf"$\:+\:\beta_{m}^{{\top}}\bar{{f}}_c$", "k")], centre=False)  # terms aligned
        ax.text(x - half + 3, yc, "$-$", fontsize=7, va="baseline")
        ax.plot([x - half + 3, x + half - 3], [yc - 5.5, yc - 5.5], color="k", lw=0.6)
        formula(x, yd, [(rf"$\beta_{m}^{{\top}}(\bar{{f}}_b-\bar{{f}}_c)\:+\:$", "k"), (rf"$\theta_{m}$", red)])
    xm = (xs["T"] + xs["R"]) / 2
    ax.plot([xs["T"], xs["T"], xs["R"], xs["R"]], [yd - 6, yk, yk, yd - 6], color=dark, lw=0.6)
    ax.annotate("", xy=(xm, yf + 8), xytext=(xm, yk),
                arrowprops=dict(arrowstyle="-|>", color=dark, lw=0.6, mutation_scale=6, shrinkA=0, shrinkB=0))
    formula(xm, yf, [(r"$\mathbb{E}\,\hat\theta\;=\;$", "k"), (r"$\theta_T-\theta_R$", red), (r"$\:+\:\Delta$", "k")])
    lab = dict(ha="left", va="baseline", fontsize=7)
    note = dict(ha="left", va="baseline", fontsize=6.3, color=faint)
    ax.text(2, yb, "Benchmark $b$", **lab)
    ax.text(2, yc, "Counterpart $c$", **lab)
    ax.text(2, yd + 2.5, "Within each model, $b-c$", **lab)
    ax.text(2, yd - 5, r"removes model strength $\alpha$", **note)
    ax.text(2, yf + 2.5, "Between models, $T-R$", **lab)
    ax.text(2, yf - 5, "removes the text difference", **note)
    save(fig, "fig_overview_v2")


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.02)  # for the README
    print(f"wrote {OUT / name}.pdf and .png")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    figure_overview()
    figure_gsm8k()
    figure_swebench()


if __name__ == "__main__":
    main()
