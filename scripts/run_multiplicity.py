"""Multiplicity checks for the manuscript, and the other numbers it quotes from the grid.

GSM8K (K2-Horizon-0.9B against DCLM-1B, GSM8K test against GSM1k, length balanced by reweighting,
metrics/calibration.py): the grid's bootstrap is reproduced from results/runs/proxy_grid_per_item.parquet
with the same weights, seed and draws as scripts/run_proxy_grid.py (asserted against
results/proxy_grid_summary.csv). Survivors are counted under Benjamini-Hochberg (valid under independence
or positive dependence) and the Westfall-Young single-step max-T, which takes its critical value from the
joint bootstrap and so uses the actual dependence between the 98 defined combinations. Every rule uses
z = estimate / bootstrap sd: nominal significance is |z| > 1.96, BH's p-values are two-sided normal
p-values of z, and the intervals printed for Table 1 are estimate +- 1.96 sd.

Adjusted estimate (manuscript eq. 5): within the counterpart the per-item difference S_T - S_R is
regressed on seven measured properties of each question, and the fitted coefficients times the
benchmark-minus-counterpart property means are subtracted, all under the length weights. The regression
is refit in every replicate, on the same resamples, and the same corrections are applied.

Also printed: each model's own gap between the benchmarks, the unbalanced counts, the comparison models
and the OLMo-2 contrast (nominal and BH counts, z of the Table 1 rows), the train comparisons of
scripts/run_train_control.py, and cross-entropy on the perplexity-ratio scale, exp(estimate).

Breakdown bias (manuscript eq. 6): each Table 1 row's |estimate| - 1.96 sd against the largest bias the placebo
allows for the same combination, |estimate| + 1.96 sd.

Known doses: DCLM-1B continued on GSM8K train for 1, 3 and 10 epochs (scripts/train_continued.py) against
DCLM-1B, read from results/calibration/ep<k>/, which run_proxy_grid.py --no-report and run_train_control.py
write from configs/panel_calibration_ep<k>.json. Printed beside K2's numbers for the same comparisons.

SWE-bench: Benjamini-Hochberg within each model's 92 combinations. The 7 rank combinations whose
value depends on the unknown rank of tokens outside the server's top 1,000 are left out; rank with probability and with Gaussian weights put almost no weight on those tokens and
stay. A combination counts when it survives under both tail assumptions with the same sign (z_A, z_B
in the DiD CSVs of scripts/run_swebench_did.py).

    .venv-ref/bin/python scripts/run_multiplicity.py
"""

import json
import re
import sys
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from metrics import proxy_grid as pg  # noqa: E402
from metrics.calibration import balance, did, length_bins, resamples  # noqa: E402

TARGET, REFERENCE = "IFM/K2-Horizon-0.9B", "TRI-ML/DCLM-1B"
Q, Z95 = 0.05, 1.959964
SWE_MODELS = ["glm-5.3", "kimi-k3.1-pro", "qwen36-35b-a3b", "k2-horizon-mova"]
TAIL_DEPENDENT = {f"rank__{w}" for w in pg.WEIGHTINGS} - {"rank__probability", "rank__gaussian_nll"}
CE = "cross_entropy__uniform"
PROPERTIES = ["digits/byte", "numbers/byte", "names/byte", "log bytes", "units/byte", "K2 tokens/unit", "DCLM tokens/unit"]
TABLE1_DETECTORS = ["minkpp_score__min_k_pp_10", CE]  # Table 1's last two rows, after the BH survivors
COMPARISONS = ["OLMo-2-1B-before-midtraining", "OLMo-2-1B-after-minus-before"]  # placebo, positive control
DOSES = (1, 3, 10)  # epochs of continued training on GSM8K train


def p_two_sided(z: np.ndarray) -> np.ndarray:
    return np.array([erfc(abs(v) / sqrt(2)) for v in z])


def z_of(p: float) -> float:
    """Two-sided p-value -> critical |z| (bisection on erfc)."""
    lo, hi = 0.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if erfc(mid) > p else (lo, mid)
    return sqrt(2) * (lo + hi) / 2


def step_up(p: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Hochberg step-up at level q."""
    m = len(p)
    order = np.argsort(p)
    ok = p[order] <= q * np.arange(1, m + 1) / m
    keep = np.zeros(m, bool)
    if ok.any():
        keep[order[: ok.nonzero()[0].max() + 1]] = True
    return keep


def counts(z: np.ndarray) -> str:
    """Nominal and BH counts, toward / against exposure, over the defined z values."""
    z = z[~np.isnan(z)]
    bh = step_up(p_two_sided(z), Q)
    return (f"|z| > 1.96 {int((z < -Z95).sum())} / {int((z > Z95).sum())}, "
            f"BH {int((bh & (z < 0)).sum())} / {int((bh & (z > 0)).sum())} (of {len(z)})")


def properties(benchmark: str, items: pd.DataFrame) -> np.ndarray:
    """Seven properties per question: digits, numbers and capitalized words
    that do not open a sentence, each per byte; log length; shared units per byte; tokens per unit
    for each tokenizer."""
    with (ROOT / "data" / f"{benchmark}_test.jsonl").open(encoding="utf-8") as f:
        text = {r["item_id"]: r["question"] for r in map(json.loads, f)}
    tokens = {m: pd.read_parquet(ROOT / "results" / "runs" / f"{m.replace('/', '_')}__{benchmark}__raw.parquet",
                                 columns=["item_id", "byte_start"]).dropna().groupby("item_id").size()
              for m in (TARGET, REFERENCE)}  # text tokens only: the start token has no bytes
    rows = []
    for item, nb, nu in zip(items.item_id, items.n_bytes, items.n_units):
        q = text[item]
        names = sum(re.fullmatch(r"[A-Z][a-z]+", w) is not None
                    for s in re.split(r"(?<=[.!?])\s+", q) for w in re.findall(r"[A-Za-z][A-Za-z'’]*", s)[1:])
        rows.append([len(re.findall(r"[0-9]", q)) / nb, len(re.findall(r"\d+(?:[.,]\d+)*", q)) / nb, names / nb,
                     np.log(nb), nu / nb, tokens[TARGET][item] / nu, tokens[REFERENCE][item] / nu])
    return np.array(rows)


def adjuster(X0: np.ndarray, X1: np.ndarray, y1: np.ndarray):
    """f(w0, w1) -> the measured part of Delta per replicate, (b_T - b_R)'(f_b - f_c): b from the
    regression of the counterpart's per-item difference y1 on its properties X1, f the property means
    of the two sets, both under the replicate's item weights w0, w1 (rows summing to 1)."""
    Xi = np.column_stack([np.ones(len(X1)), X1])
    n, k = Xi.shape
    xx = (Xi[:, :, None] * Xi[:, None, :]).reshape(n, -1)
    xy = (Xi[:, :, None] * y1[:, None, :]).reshape(n, -1)

    def term(w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        beta = np.linalg.solve((w1 @ xx).reshape(-1, k, k), (w1 @ xy).reshape(-1, k, y1.shape[1]))[:, 1:]
        return np.einsum("cp,cpk->ck", w0 @ X0 - w1 @ X1, beta)
    return term


def correct(label: str, point: np.ndarray, boots: np.ndarray, names: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    sd = boots.std(0, ddof=1)
    z = point / sd
    p = p_two_sided(z)
    m = len(p)
    bh = step_up(p, Q)
    crit = np.quantile(np.abs((boots - point) / sd).max(1), 1 - Q)
    rows = pd.DataFrame([  # critical |z| of each rejection region on this data
        ("nominal, normal p < 0.05", z_of(Q), int((p < Q).sum())),
        ("Benjamini-Hochberg", z_of(bh.sum() * Q / m) if bh.any() else np.nan, int(bh.sum())),
        ("max-T (Westfall-Young)", crit, int((np.abs(z) > crit).sum())),
    ], columns=["method", "critical_abs_z", "survivors"])
    print(f"{label}: {m} defined combinations, |z| > 1.96 toward / against exposure "
          f"{int((z < -Z95).sum())} / {int((z > Z95).sum())}; BH's first step needs |z| > {z_of(Q / m):.2f}")
    print(rows.to_string(index=False, float_format="%.2f"))
    mt = np.abs(z) > crit
    print("  survivors of BH: " + (", ".join(f"{n} ({v:.2f})" for n, v in zip(names[bh], z[bh])) or "none"))
    print("  survivors of max-T: " + (", ".join(f"{n} ({v:.2f})" for n, v in zip(names[mt], z[mt])) or "none"))
    return z, rows


def ratio(e: float, half: float) -> str:
    """A cross-entropy estimate and its 95% half-width on the perplexity-ratio scale."""
    return f"exp = {np.exp(e):.3f} [{np.exp(e - half):.3f}, {np.exp(e + half):.3f}]"


def gsm8k() -> list[str]:
    """Prints the GSM8K numbers; returns the max-T survivors in Table 1's order."""
    d = pd.read_parquet(ROOT / "results" / "runs" / "proxy_grid_per_item.parquet")
    V, items = {}, {}
    for b in ("gsm8k", "gsm1k"):
        for m in (TARGET, REFERENCE):
            sub = d[(d.model_id == m) & (d.benchmark == b)].sort_values("item_id")
            V[b, m] = sub[pg.COMBOS].to_numpy(float)
            items.setdefault(b, sub[["item_id", "n_bytes", "n_units"]].reset_index(drop=True))
    nb8, nb1 = (items[b].n_bytes.to_numpy(float) for b in ("gsm8k", "gsm1k"))
    bins = length_bins(nb8, nb1)
    d8, d1 = V["gsm8k", TARGET] - V["gsm8k", REFERENCE], V["gsm1k", TARGET] - V["gsm1k", REFERENCE]
    w8, w1 = balance(np.ones((1, len(d8))), np.ones((1, len(d1))), bins)
    print(f"GSM8K test {len(d8)} and GSM1k {len(d1)} questions: mean bytes {nb8.mean():.1f} / {nb1.mean():.1f}, "
          f"length-balanced {(w8 @ nb8)[0]:.1f} / {(w1 @ nb1)[0]:.1f}; "
          f"effective sizes {1 / (w8**2).sum():.0f} / {1 / (w1**2).sum():.0f}")
    j = pg.COMBOS.index(CE)
    for label, x in (("GSM8K", (w8 @ d8)[0, j]), ("GSM1k", (w1 @ d1)[0, j])):
        print(f"  {CE}, K2 - DCLM on {label}: {x:+.4f} nats/unit, exp = {np.exp(x):.3f}")

    X8, X1 = properties("gsm8k", items["gsm8k"]), properties("gsm1k", items["gsm1k"])
    term = adjuster(X8, X1, d1)
    point = (w8 @ d8 - w1 @ d1)[0]
    point_adj = point - term(w8, w1)[0]
    boots, boots_adj = [], []
    for c8, c1 in resamples(len(d8), len(d1)):
        r8, r1 = balance(c8, c1, bins)
        boots.append(r8 @ d8 - r1 @ d1)
        boots_adj.append(boots[-1] - term(r8, r1))
    boots, boots_adj = np.concatenate(boots), np.concatenate(boots_adj)
    defined = boots.std(0, ddof=1) > 0
    names = np.array(pg.COMBOS)[defined]
    point, point_adj, boots, boots_adj = point[defined], point_adj[defined], boots[:, defined], boots_adj[:, defined]

    z, rows = correct("GSM8K, K2-Horizon-0.9B vs DCLM-1B, length-balanced", point, boots, names)
    maxt = np.abs(z) > rows.set_index("method").critical_abs_z["max-T (Westfall-Young)"]
    s = pd.read_csv(ROOT / "results" / "proxy_grid_summary.csv").set_index("combo").loc[names]
    t = pd.read_csv(ROOT / "results" / "train_grid_summary.csv")
    zt = t[t.comparison == "GSM8K train vs GSM1k"].set_index("combo").matched_z.loc[names].to_numpy()
    assert np.allclose(z, s["z__K2-Horizon-0.9B"].to_numpy(), atol=1e-9), "bootstrap not reproduced"
    rows.to_csv(ROOT / "results" / "multiplicity_summary.csv", index=False)  # read by plot_manuscript_figures.py
    sd = boots.std(0, ddof=1)
    bh = step_up(p_two_sided(z), Q)
    table1 = list(names[bh][np.argsort(z[bh])]) + [n for n in TABLE1_DETECTORS if n not in names[bh]]
    print("  BH survivors by z (* also max-T), then the detectors: estimate [+- 1.96 sd], z, retained, train z, "
          + ", ".join(COMPARISONS))
    for n in table1:
        i = int(np.flatnonzero(names == n)[0])
        print(f"   {'*' if maxt[i] else ' '}{n:34s} {point[i]:+.4f} [{point[i] - Z95 * sd[i]:+.4f}, {point[i] + Z95 * sd[i]:+.4f}]  "
              f"z {z[i]:+.2f}  {s.retained_pct[n]:.0f}%  {zt[i]:+.1f}  "
              + "  ".join(f"{s[f'z__{c}'][n]:+.1f}" for c in COMPARISONS))
    i = int(np.flatnonzero(names == CE)[0])
    print(f"  {CE}: {ratio(point[i], Z95 * sd[i])}")
    zu = s["z_unmatched__K2-Horizon-0.9B"].to_numpy()
    print(f"  unbalanced: |z| > 1.96 toward / against {int((zu < -Z95).sum())} / {int((zu > Z95).sum())}; "
          f"{CE} z {s['z_unmatched__K2-Horizon-0.9B'][CE]:+.2f} unbalanced, {z[i]:+.2f} balanced; "
          f"BH survivors keep {s.retained_pct[names[bh]].min():.0f}-{s.retained_pct[names[bh]].max():.0f}% of their estimate")

    z_adj, _ = correct("Adjusted for seven measured properties (eq. 5)", point_adj, boots_adj, names)
    nominal = np.abs(z) > Z95
    share = (point - point_adj)[nominal] / point[nominal]
    print(f"  share of the estimate removed, median over the {nominal.sum()} nominal combinations: {np.median(share):.0%}")
    for n in table1:
        i = int(np.flatnonzero(names == n)[0])
        print(f"    {n:34s} {point[i]:+.4f} -> {point_adj[i]:+.4f}  z {z[i]:+.2f} -> {z_adj[i]:+.2f}")
    # which properties carry the removed part, at the point estimate (weighted least squares)
    Xi, sw = np.column_stack([np.ones(len(X1)), X1]), np.sqrt(w1[0])[:, None]
    beta = np.linalg.lstsq(Xi * sw, d1[:, defined] * sw, rcond=None)[0][1:]
    part = beta * (w8 @ X8 - w1 @ X1)[0][:, None]  # (property, combination)
    share = part[:, nominal] / part[:, nominal].sum(0)
    print("  share of the removed part by property, median over the nominal combinations: "
          + ", ".join(f"{p} {v:.0%}" for p, v in zip(PROPERTIES, np.median(share, 1))))
    i = int(np.flatnonzero(names == "rank__gaussian_nll")[0])
    print("  rank__gaussian_nll: " + ", ".join(f"{p} {v:+.3f}" for p, v in zip(PROPERTIES, part[:, i])))

    for m, label in ((REFERENCE, "DCLM-1B"), (TARGET, "K2-Horizon-0.9B")):  # one model alone
        e, bs = did(V["gsm8k", m], V["gsm1k", m], bins)
        sd_m = bs.std(0, ddof=1)
        ok = sd_m > 1e-12  # top-1 miss on Min-K%++'s units is 1 for every item: no spread
        zm = e[ok] / sd_m[ok]
        print(f"{label}'s own gap, GSM8K - GSM1k: |z| > 1.96 harder on GSM8K / easier "
              f"{int((zm > Z95).sum())} / {int((zm < -Z95).sum())} of {int(ok.sum())}")
    for c in [col[3:] for col in s.columns if col.startswith("z__") and col != "z__K2-Horizon-0.9B"]:
        print(f"{c}: {counts(s[f'z__{c}'].to_numpy())}")

    for comp, g in t.groupby("comparison", sort=False):
        print(f"{comp}: {counts(g.matched_z.to_numpy())}; effective sizes {g.n_eff_a.iloc[0]:.0f} / {g.n_eff_b.iloc[0]:.0f}")
    rep = np.sign(zt) == np.sign(z)
    for side, mask in (("toward", z < -Z95), ("against", z > Z95)):
        print(f"  replication on train, {side}: {int((mask & rep & (np.abs(zt) > Z95)).sum())} of {int(mask.sum())} "
              f"significant with the same sign, {int((mask & rep).sum())} with the same sign")
    print(f"  Spearman of test z and train z over {len(z)}: {pd.Series(z).rank().corr(pd.Series(zt).rank()):.2f}")
    return [n for n in table1 if maxt[int(np.flatnonzero(names == n)[0])]]


def doses(survivors: list[str]) -> None:
    def ce(t: pd.DataFrame, comparison: str) -> tuple[float, float]:  # cross-entropy x uniform: estimate, sd
        r = t[t.comparison == comparison].set_index("combo").loc[CE]
        return r.matched, r.matched_sd

    def cut(e: float, sd: float) -> str:  # reduction in per-unit perplexity, percent [95%]
        return f"{100 * -np.expm1(e):.1f}% [{100 * -np.expm1(e + Z95 * sd):.1f}, {100 * -np.expm1(e - Z95 * sd):.1f}]"

    def table(name: str, est: dict, z: pd.Series, z_tt: pd.Series) -> None:  # one column of appendix Table 2
        print(f"  {name}: " + "; ".join(f"{c} {ratio(e, Z95 * sd)}" for c, (e, sd) in est.items()))
        print(f"      test vs GSM1k {counts(z.to_numpy())}; test vs train {counts(z_tt.to_numpy())}; "
              "z of the max-T survivors and cross-entropy " + " ".join(f"{z[n]:+.1f}" for n in [*survivors, CE]))

    comps = ("GSM8K test vs GSM1k", "GSM8K train vs GSM1k", "GSM8K test vs GSM8K train")
    s = pd.read_csv(ROOT / "results" / "proxy_grid_summary.csv").set_index("combo")
    t = pd.read_csv(ROOT / "results" / "train_grid_summary.csv")
    zk2 = s["z__K2-Horizon-0.9B"]
    k2 = {comps[0]: (s["DiD__K2-Horizon-0.9B"][CE], s["DiD__K2-Horizon-0.9B"][CE] / zk2[CE]),
          **{c: ce(t, c) for c in comps[1:]}}  # test vs GSM1k from the grid itself, as everywhere else
    print("Known doses, DCLM-1B continued on GSM8K train vs DCLM-1B; cross-entropy as the drop in per-unit perplexity "
          "relative to GSM1k [95%], then appendix Table 2: exp(estimate) [95%] per comparison, counts, z")
    one = {}
    for k in DOSES:
        cfg = json.loads((ROOT / "configs" / f"panel_calibration_ep{k}.json").read_text(encoding="utf-8"))
        label = {m["model_id"]: m["label"] for m in cfg["panel"]}[cfg["target"]]
        g = pd.read_csv(ROOT / "results" / "calibration" / f"ep{k}" / "proxy_grid_summary.csv").set_index("combo")
        tk = pd.read_csv(ROOT / "results" / "calibration" / f"ep{k}" / "train_grid_summary.csv")
        z = g[f"z__{label}"]
        est = {comps[0]: (g[f"DiD__{label}"][CE], g[f"DiD__{label}"][CE] / z[CE]), **{c: ce(tk, c) for c in comps[1:]}}
        if k == 1:
            one = est
        print(f"  {k:2d} epochs: test {cut(*est[comps[0]])}; train {cut(*est[comps[1]])}")
        table(f"{k} epochs", est, z, tk[tk.comparison == comps[2]].set_index("combo").matched_z)
    table("K2", k2, zk2, t[t.comparison == comps[2]].set_index("combo").matched_z)
    e, sd = k2[comps[0]]
    print("  K2 / one epoch on the log scale: " + ", ".join(f"{c} {k2[c][0] / one[c][0]:.2f}" for c in comps)
          + f"; test vs GSM1k at most {(abs(e) + Z95 * sd) / abs(one[comps[0]][0]):.2f} (95% end)")


def breakdown(survivors: list[str]) -> None:
    """Eq. 6: a significant estimate withstands any bias below |estimate| - 1.96 sd. Compared with the largest bias
    the placebo allows for the same combination, |placebo estimate| + 1.96 sd, since its estimate alone cannot be
    told apart from zero. Also cross-entropy on the perplexity-ratio scale for the placebo and the positive control,
    and K2's interval widened by that largest bias (the interval of section 3.5 with delta set to it)."""
    s = pd.read_csv(ROOT / "results" / "proxy_grid_summary.csv").set_index("combo")
    placebo, positive = COMPARISONS

    def est(model: str, combo: str) -> tuple[float, float]:  # estimate, sd
        e, z = s[f"DiD__{model}"][combo], s[f"z__{model}"][combo]
        return e, abs(e / z)

    print("Breakdown bias against the largest bias the placebo allows (|estimate| + 1.96 sd), same combination:")
    for n in [*survivors, CE]:
        (e, sd), (ep, sdp) = est("K2-Horizon-0.9B", n), est(placebo, n)
        d, up = abs(e) - Z95 * sd, abs(ep) + Z95 * sdp
        print(f"  {n:36s} breakdown {d:+.4f}; placebo {ep:+.4f}, largest {up:.4f}; {d / up:.2f} times "
              f"({d / abs(ep):.1f} times the placebo's estimate)")
    for name, model in (("placebo", placebo), ("positive control", positive)):
        e, sd = est(model, CE)
        print(f"  {CE}, {name}: {ratio(e, Z95 * sd)}")
    (e, sd), (ep, sdp) = est("K2-Horizon-0.9B", CE), est(placebo, CE)
    print(f"  {CE}, K2 widened by the placebo's largest bias: {ratio(e, abs(ep) + Z95 * sdp + Z95 * sd)}")


def swebench() -> None:
    print("SWE-bench, BH at 5% within 92 combinations (7 tail-dependent rank combinations left out), "
          "same sign under both tail assumptions: toward / against")
    for meas in ("swebench_verified_patch", "swebench_verified"):
        for model in SWE_MODELS:
            d = pd.read_csv(ROOT / "results" / "api_runs" / f"{model}__{meas}__did_vs_TRI-ML_DCLM-1B.csv")
            d = d[~d.combo.isin(TAIL_DEPENDENT)].dropna(subset=["z_A", "z_B"])
            same = np.sign(d.z_A.to_numpy()) == np.sign(d.z_B.to_numpy())
            p = np.where(same, np.maximum(p_two_sided(d.z_A.to_numpy()), p_two_sided(d.z_B.to_numpy())), 1.0)
            keep = step_up(p, Q)
            toward = int((keep & (d.z_A.to_numpy() < 0)).sum())
            r = d.set_index("combo").loc[CE]
            half = Z95 * abs(r.DiD_A / r.z_A)  # cross-entropy does not depend on the tail assumption
            print(f"  {meas:24s} {model:16s} {toward} / {int(keep.sum()) - toward}   (of {len(d)});  {CE} "
                  f"{r.DiD_A:+.3f}, {ratio(r.DiD_A, half)}; reference gap {r.R_term:+.3f}, "
                  f"{ratio(r.R_term, Z95 * r.R_term / r.R_term_z)}; breakdown {abs(r.DiD_A) - half:+.3f}, "
                  f"interval within {abs(r.DiD_A) + half:.3f} of zero")


if __name__ == "__main__":
    survivors = gsm8k()
    breakdown(survivors)
    doses(survivors)
    swebench()
