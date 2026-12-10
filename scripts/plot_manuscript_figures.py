"""The two figures of manuscript v2 (docs/manuscript/manuscript_v2.tex), in the ICML 2026 layout.

ICML asks for no titles inside the graphic (the caption below does that job), fonts that match the
10 pt Times text, and no Type-3 fonts: panels are labelled (a), (b), ... underneath, text is Times
New Roman embedded as TrueType, and widths are the ICML text width (6.75 in). Every quantity drawn
carries its uncertainty, and the script prints the statistics the captions quote.

Figure 1, GSM8K: (a) the 98 defined combinations sorted by z, with the rejection regions of the 95%
interval, Benjamini-Hochberg and max-T (critical values from results/multiplicity_summary.csv,
written by scripts/run_multiplicity.py); (b) each combination's z on GSM8K test vs GSM1k (where the
20 were selected) against GSM8K train vs GSM1k (training questions the selection never saw, same GSM1k).

Figure 2, SWE-bench Verified against the fresh counterpart, four lab-server models: (a) the gold-patch
surprise gap of each model and of the reference, with 95% bootstrap intervals; (b) the share of issues
recalled, with Wilson intervals and Fisher's exact test; (c) the file-localization accuracy gap with its
95% bootstrap interval. Reads what scripts/run_swebench_did.py and scripts/run_localization.py write to
results/api_runs/.

v1 of the manuscript (manuscript.tex) is frozen with the figure files it was built with.

    .venv-plot/bin/python scripts/plot_manuscript_figures.py
"""

import sys
from math import comb, sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from metrics.calibration import BOOTSTRAP_SEED, N_BOOTSTRAP  # noqa: E402

RES, API = ROOT / "results", ROOT / "results" / "api_runs"
OUT = ROOT / "docs" / "manuscript"
TARGET = "K2-Horizon-0.9B"
MODELS = ["glm-5.3", "kimi-k3.1-pro", "qwen36-35b-a3b", "k2-horizon-mova"]
BLUE, ORANGE, GRAY = "#1f77b4", "#ff7f0e", "#7f7f7f"  # matplotlib's default cycle
HITS = 0.10  # an issue counts as recalled when over 10% of its most surprising tenth is guessed first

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
    g = pd.read_csv(RES / "proxy_grid_summary.csv").dropna(subset=[f"z__{TARGET}"])
    z = g[f"z__{TARGET}"].to_numpy()
    crit = pd.read_csv(RES / "multiplicity_summary.csv").set_index("method").critical_abs_z
    cut = {"bh": crit["Benjamini-Hochberg"], "maxt": crit["max-T (Westfall-Young)"]}
    nominal = g[f"significant__{TARGET}"].to_numpy(bool)  # 95% percentile interval excludes zero
    bh = np.abs(z) >= cut["bh"]
    t = pd.read_csv(RES / "train_grid_summary.csv")
    zt = t[t.comparison == "GSM8K train vs GSM1k"].set_index("combo")["matched_z"].reindex(g["combo"]).to_numpy()

    styles = [(~nominal, dict(marker="o", ms=3, color=GRAY, alpha=0.55, mec="none")),
              (nominal & ~bh, dict(marker="o", ms=3.4, color=BLUE, mfc="white", mew=0.8)),
              (bh, dict(marker="o", ms=3.8, color=BLUE, mec="none"))]
    lines = [(-1.96, ":", "95% CI excludes 0"), (-cut["bh"], "--", "Benjamini–Hochberg (FDR 5%)"),
             (-cut["maxt"], "-.", "max-$T$ (FWER 5%)")]

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 2.15), gridspec_kw={"wspace": 0.27})
    s = np.argsort(z)
    x = np.arange(1, len(z) + 1)
    for mask, kw in styles:
        a.plot(x[mask[s]], z[s][mask[s]], ls="", **kw)
    for y, ls, _ in lines:
        a.axhline(y, color="k", lw=0.7, ls=ls)
    a.axhline(0, color="0.4", lw=0.5)
    a.set_xlim(0, len(z) + 1)
    a.set_xticks([1, 25, 50, 75, len(z)])
    a.set_ylim(-4.0, 2.5)
    a.set_xlabel("Metric combination (sorted by $z$)")
    a.set_ylabel("$z$, GSM8K test vs. GSM1k")
    grid(a, "y")
    panel(a, "(a)", -0.27)

    for mask, kw in styles:
        b.plot(z[mask], zt[mask], ls="", **kw)
    b.axvline(-1.96, color="k", lw=0.7, ls=":")
    b.axhline(-1.96, color="k", lw=0.7, ls=":")
    b.axhline(0, color="0.4", lw=0.5)
    b.axvline(0, color="0.4", lw=0.5)
    b.set_xlim(-4.0, 2.5)
    b.set_ylim(-12.8, 4.5)
    b.set_yticks([-12, -8, -4, 0, 4])
    b.set_xlabel("$z$, GSM8K test vs. GSM1k (selection)")
    b.set_ylabel("$z$, GSM8K train vs. GSM1k")
    grid(b)
    panel(b, "(b)", -0.27)

    n_bh, n_nom = int(bh.sum()), int(nominal.sum())
    marks = [Line2D([], [], ls="", **kw) for _, kw in styles[::-1]]
    mark_labels = [f"Survives BH ({n_bh})", f"CI excludes 0 only ({n_nom - n_bh})", f"Not significant ({len(z) - n_nom})"]
    rules = [Line2D([], [], color="k", lw=0.7, ls=ls) for _, ls, _ in lines]
    # matplotlib fills legend columns first: interleave so markers form the top row, rules the bottom
    handles = [h for pair in zip(marks, rules) for h in pair]
    labels = [lab for pair in zip(mark_labels, [lab for _, _, lab in lines]) for lab in pair]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.93), ncol=3, columnspacing=1.2,
               handletextpad=0.4, borderpad=0.4)
    sel = nominal
    rep = int((sel & (zt < -1.96)).sum())
    print(f"Figure 1: {n_nom} nominal, {n_bh} BH; {rep} of {n_nom} replicate (z < -1.96 on train); "
          f"Spearman(test z, train z) over {len(z)} = {spearman(z, zt):.2f}; "
          f"survivors' train z {np.round(zt[bh], 1).tolist()}")
    save(fig, "fig_gsm8k_v2")


def did(model: str, measurement: str) -> tuple[pd.Series, pd.DataFrame]:
    stem = API / f"{model}__{measurement}__did_vs_TRI-ML_DCLM-1B"
    per_item = pd.read_csv(f"{stem}__per_item.csv")
    return pd.read_csv(f"{stem}.csv").set_index("combo"), per_item[per_item.matched]


def gap_ci(p: pd.DataFrame, col: str, sets: tuple[str, str], rng) -> tuple[float, float, float]:
    """Verified-minus-counterpart mean of col with a 95% percentile bootstrap interval, items
    resampled within each set."""
    v, c = (p.loc[p.set == s, col].to_numpy(float) for s in sets)
    point = v.mean() - c.mean()
    bv = rng.multinomial(len(v), np.full(len(v), 1 / len(v)), size=N_BOOTSTRAP) @ v / len(v)
    bc = rng.multinomial(len(c), np.full(len(c), 1 / len(c)), size=N_BOOTSTRAP) @ c / len(c)
    lo, hi = np.percentile(bv - bc, (2.5, 97.5))
    return point, lo, hi


def wilson(k: int, n: int, zc: float = 1.959964) -> tuple[float, float]:
    ph, d = k / n, 1 + zc**2 / n
    mid, half = (ph + zc**2 / (2 * n)) / d, zc * sqrt(ph * (1 - ph) / n + zc**2 / (4 * n**2)) / d
    return mid - half, mid + half


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Fisher's exact test for [[a, b], [c, d]]: sum of the hypergeometric probabilities no larger
    than the observed table's."""
    r1, c1, n = a + b, a + c, a + b + c + d
    pr = lambda x: comb(c1, x) * comb(n - c1, r1 - x) / comb(n, r1)  # noqa: E731
    obs = pr(a)
    return float(sum(pr(x) for x in range(max(0, r1 - (n - c1)), min(r1, c1) + 1) if pr(x) <= obs * (1 + 1e-9)))


def figure_swebench() -> None:
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.75, 1.95), sharey=True, gridspec_kw={"wspace": 0.12})
    y = np.arange(len(MODELS))
    h = 0.36
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    eb = dict(ecolor="k", elinewidth=0.7, capthick=0.7)

    # (a) gold patch: Verified-minus-counterpart surprise reduction, target and reference
    print("Figure 2a, surprise reduction on Verified (nats/unit) [95% CI], target / reference:")
    gaps = []
    for mdl in MODELS:
        summ, p = did(mdl, "swebench_verified_patch")
        sets = ("swebench_verified_patch", "swebench_control_patch")
        tg, rg = (gap_ci(p, f"{w}__cross_entropy__uniform", sets, rng) for w in ("T", "R"))
        assert np.isclose(tg[0], summ.loc["cross_entropy__uniform", "T_term_A"], atol=1e-4)  # per-item CSV keeps 6 digits
        assert np.isclose(rg[0], summ.loc["cross_entropy__uniform", "R_term"], atol=1e-4)
        gaps.append([-tg[0], -tg[2], -tg[1], -rg[0], -rg[2], -rg[1]])  # reduction = minus the gap
        print(f"  {mdl:16s} {-tg[0]:.3f} [{-tg[2]:.3f}, {-tg[1]:.3f}] / {-rg[0]:.3f} [{-rg[2]:.3f}, {-rg[1]:.3f}]")
    g = np.array(gaps)
    a.barh(y - h / 2, g[:, 0], h, color=BLUE, label="Target model",
           xerr=[g[:, 0] - g[:, 1], g[:, 2] - g[:, 0]], error_kw=eb)
    a.barh(y + h / 2, g[:, 3], h, color=GRAY, label="Reference (DCLM-1B)",
           xerr=[g[:, 3] - g[:, 4], g[:, 5] - g[:, 3]], error_kw=eb)
    a.axvline(0, color="0.4", lw=0.5)
    a.set_xlim(-0.12, 0.5)
    a.set_xlabel("Surprise reduction on Verified (nats/unit)")
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, handlelength=1.2, columnspacing=0.8)
    a.set_yticks(y, MODELS)
    a.invert_yaxis()
    grid(a, "x")
    panel(a, "(a)", -0.31)

    # (b) issue text: share of issues whose most surprising tenth the model still guesses first
    print("Figure 2b, issues recalled, Verified / counterpart of 210, Fisher exact p:")
    col, shares = "T__top1_miss__min_k_pp_10", []
    for mdl in MODELS:
        p = did(mdl, "swebench_verified")[1]
        k = [int(((1 - p.loc[p.set == s, col]) > HITS).sum()) for s in ("swebench_verified", "swebench_control")]
        n = [int((p.set == s).sum()) for s in ("swebench_verified", "swebench_control")]
        pv = fisher_two_sided(k[0], n[0] - k[0], k[1], n[1] - k[1])
        print(f"  {mdl:16s} {k[0]} / {k[1]} (n {n[0]}, {n[1]}), p = {pv:.2g}")
        shares.append([100 * k[0] / n[0], *(100 * w for w in wilson(k[0], n[0])),
                       100 * k[1] / n[1], *(100 * w for w in wilson(k[1], n[1]))])
    s = np.array(shares)
    b.barh(y - h / 2, s[:, 0], h, color=ORANGE, label="Verified", xerr=[s[:, 0] - s[:, 1], s[:, 2] - s[:, 0]], error_kw=eb)
    b.barh(y + h / 2, s[:, 3], h, color=GRAY, label="Counterpart", xerr=[s[:, 3] - s[:, 4], s[:, 5] - s[:, 3]], error_kw=eb)
    b.set_xlim(0, 36)
    b.set_xlabel("Issues recalled (%)")
    b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, handlelength=1.2, columnspacing=0.8)
    grid(b, "x")
    panel(b, "(b)", -0.31)

    # (c) file localization: accuracy gap with its 95% bootstrap interval
    loc = pd.read_csv(API / "localization_summary.csv").set_index("model").loc[MODELS]
    diff = 100 * loc.all_diff.to_numpy()
    err = np.vstack([diff - 100 * loc.all_ci_low.to_numpy(), 100 * loc.all_ci_high.to_numpy() - diff])
    c.errorbar(diff, y, xerr=err, fmt="o", ms=3.8, color="k", **eb)
    c.axvline(0, color="0.4", lw=0.6, ls="--")
    c.set_xlim(-15, 30)
    c.set_xlabel("Accuracy gap, Verified $-$ counterpart (points)")
    grid(c, "x")
    panel(c, "(c)", -0.31)
    for ax in (b, c):
        ax.tick_params(axis="y", length=0)
    save(fig, "fig_swebench_v2")


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.02)  # for the README
    print(f"wrote {OUT / name}.pdf and .png")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    figure_gsm8k()
    figure_swebench()


if __name__ == "__main__":
    main()
