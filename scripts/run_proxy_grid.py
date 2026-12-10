"""Proxy-metric grid (arXiv 2605.18607): the length-matched difference of differences for
every core metric x weighting pair, and the report built around it.

Writes the grid as a Markdown section to the report path in configs/panel.json (docs/_grid.md).
Every per-item score goes to <work-dir>/runs/proxy_grid_per_item.parquet, every summary number to
<work-dir>/proxy_grid_summary.csv, and one table per core metric to
<work-dir>/proxy_grid_tables.md, so any combination can be re-read, or a new statistic
computed, without re-scoring.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from metrics import panel as panel_mod  # noqa: E402
from metrics import proxy_grid as pg  # noqa: E402
from metrics.proxy_grid import METRIC_LABEL, WEIGHT_NAME  # noqa: E402
from metrics.calibration import (  # noqa: E402
    BOOTSTRAP_SEED,
    N_BOOTSTRAP,
    excludes_zero,
    length_matched_indices,
)

BENCHMARKS = ("gsm8k", "gsm1k")
CHUNK = 500
TOP = 10

WEIGHT_LABEL = {
    "uniform": "unif",
    "probability": "p",
    "expert_disagreement": "1−p",
    "entropy": "H",
    "inverse_entropy": "1−H",
    "frequency": "freq",
    "inverse_frequency": "1−freq",
    "gaussian_nll": "gauss",
    f"min_k_pp_{pg.MIN_K_PP}": "MinK++",
}


def weight_guide(freq_lo: float, freq_hi: float) -> list[str]:
    """What each weighting puts weight on. The frequency ranges are this data's."""
    return [
        "| weighting | weight on unit u | computed from | range | high weight goes to | low weight goes to |",
        "|---|---|---|---|---|---|",
        "| uniform | 1 | nothing | always 1 | every unit equally | — |",
        "| probability (p) | the model's probability for the unit that came | the scored model "
        "| 0 to 1 | units the model predicted well: easy, predictable words | units it did not expect |",
        "| expert-disagreement (1−p) | 1 − that probability | the scored model | 0 to 1 "
        "| units the model found hard: names, numbers, unexpected words | units it was sure of |",
        "| entropy (H) | spread of the model's prediction at that position, divided by log of the "
        "vocabulary size | the scored model | 0 to 1 | positions where the model was unsure, "
        "right or wrong | positions where it was confident |",
        "| inverse entropy (1−H) | 1 − H | the scored model | 0 to 1 | positions where the model "
        "was confident, right or wrong | positions where it was unsure |",
        "| frequency | the unit's share of all units with the same text, both benchmarks pooled; "
        f"the same for both models | the text | {freq_lo:.6f} to {freq_hi:.3f} here | the most common "
        "units: punctuation, frequent words | rare units |",
        "| inverse frequency | 1 − frequency | the text "
        f"| {1 - freq_hi:.3f} to {1 - freq_lo:.3f} here | rare units, barely: in practice the same "
        "as uniform | the most common units, barely |",
        "| Gaussian-NLL | exp(−(s − m)² / 2σ²), s = the unit's surprise, m and σ its mean and SD "
        "over the question | the scored model | 0 to 1; 1 at the question's mean surprise "
        "| units of typical surprise for that question | units far easier or far harder than "
        "the question's average |",
        f"| Min-K%++ {pg.MIN_K_PP}% | 1 for the {pg.MIN_K_PP}% of units (at least one) with the "
        "lowest Min-K%++ score, else 0 | the scored model | 0 or 1 | units furthest "
        "below what the model expected at that spot | every other unit, ignored |",
    ]


def run_path(runs_dir: Path, model: str, benchmark: str) -> Path:
    return runs_dir / f"{model.replace('/', '_')}__{benchmark}__raw.parquet"


def build_per_item(P, models: list[str], runs_dir: Path, runs: list[str] | None = None,
                   names: list[str] | None = None) -> tuple[pd.DataFrame, tuple]:
    """Per-item scores for every combo, and the range the frequency weights span.

    runs[i] names model i's run files (default: its model_id); names[i] is for progress lines.
    """
    runs = runs or models
    names = names or [P.label(m) for m in models]
    items = {b: pg.load_items(b) for b in BENCHMARKS}
    n_bytes = {b: items[b].n_bytes.to_dict() for b in BENCHMARKS}
    # both models are scored on the same text units, so the runs are read in pairs
    tables = {}
    for b in BENCHMARKS:
        dfs = [pg.read_run(run_path(runs_dir, r, b)) for r in runs]
        for m, df, units in zip(models, dfs, pg.common_units(*dfs)):
            tables[(m, b)] = pg.unit_table(df, units, items[b].question.to_dict())
    frames, freqs = [], []
    for model, name in zip(models, names):
        freq = pg.unit_frequency([tables[(model, b)] for b in BENCHMARKS])
        freqs += freq.values()
        for b in BENCHMARKS:
            frames.append(pg.grid_run(tables[(model, b)], freq, n_bytes[b]))
            print(f"  grid: {name} {b}")
    return pd.concat(frames, ignore_index=True), (min(freqs), max(freqs))


def comparison_items(P, comp: dict, runs_dir: Path, keep8, keep1):
    """Per-item (model - reference) scores of one more model in the target's slot, on the
    target's length-matched items: (GSM8K rows, GSM1k rows). None if not scored yet."""
    run, label = comp.get("run", comp["model_id"]), comp["label"]
    if not all(run_path(runs_dir, run, b).exists() for b in BENCHMARKS):
        print(f"  comparison {label}: not scored yet, skipped")
        return None
    m, ref = comp["model_id"], P.reference
    per_item, _ = build_per_item(P, [m, ref], runs_dir, runs=[run, ref], names=[label, P.label(ref)])
    V = {(b, x): per_item[(per_item.model_id == x) & (per_item.benchmark == b)].sort_values("item_id")[pg.COMBOS]
         .to_numpy(float) for b in BENCHMARKS for x in (m, ref)}
    return (V["gsm8k", m] - V["gsm8k", ref])[keep8], (V["gsm1k", m] - V["gsm1k", ref])[keep1]


def did_columns(label: str, a, b) -> dict:
    """DiD columns from per-item differences a (GSM8K) and b (GSM1k), with the target's
    bootstrap (same seed, items resampled within each benchmark)."""
    point = a.mean(0) - b.mean(0)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boots = []
    for start in range(0, N_BOOTSTRAP, CHUNK):
        c = min(CHUNK, N_BOOTSTRAP - start)
        wa = rng.multinomial(len(a), np.full(len(a), 1 / len(a)), size=c)
        wb = rng.multinomial(len(b), np.full(len(b), 1 / len(b)), size=c)
        boots.append(wa @ a / len(a) - wb @ b / len(b))
    boots = np.concatenate(boots, 0)
    lo, hi = np.percentile(boots, (2.5, 97.5), axis=0)
    return {f"matched__{label}": point, f"matched_z__{label}": point / boots.std(0, ddof=1),
            f"significant__{label}": [excludes_zero(x, y) for x, y in zip(lo, hi)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    panel_mod.add_args(ap)
    ap.add_argument("--runs-dir", default="results/runs", help="where the per-token run parquets are")
    args = ap.parse_args()
    P = panel_mod.load(args)
    runs_dir = Path(args.runs_dir) if Path(args.runs_dir).is_absolute() else ROOT / args.runs_dir

    models = [P.target, P.reference]
    per_item, freq_range = build_per_item(P, models, runs_dir)
    per_item_path = P.work_dir / "runs" / "proxy_grid_per_item.parquet"
    per_item_path.parent.mkdir(parents=True, exist_ok=True)
    per_item.to_parquet(per_item_path, index=False)
    print(f"wrote {per_item_path} ({len(per_item)} rows)")

    cols = pg.COMBOS
    V, nb = {}, {}
    for b in BENCHMARKS:
        V[b] = {}
        for m in models:
            sub = per_item[(per_item.model_id == m) & (per_item.benchmark == b)].sort_values("item_id")
            V[b][m] = sub[cols].to_numpy(float)
            nb.setdefault(b, sub.n_bytes.to_numpy(float))
    bad = {m: int(np.isnan(V[b][m]).sum()) for b in BENCHMARKS for m in models}
    assert not any(bad.values()), f"NaN per-item scores (zero total weight): {bad}"

    keep8, keep1 = length_matched_indices(nb["gsm8k"], nb["gsm1k"])
    # per-item target minus reference, paired within each benchmark
    d8 = V["gsm8k"][P.target] - V["gsm8k"][P.reference]
    d1 = V["gsm1k"][P.target] - V["gsm1k"][P.reference]
    # item sets per benchmark: full (False) and length-matched (True)
    sets = {False: (d8, d1), True: (d8[keep8], d1[keep1])}

    def did(matched, w8, w1):
        """DiD as weighted item means; w8/w1 are per-item resample counts (or ones)."""
        a, b = sets[matched]
        return w8 @ a / len(a) - w1 @ b / len(b)

    point = {mt: did(mt, *(np.ones(len(x)) for x in sets[mt])) for mt in (False, True)}

    # bootstrap as resample counts: resampling item i k times is weighting it by k
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boots = {mt: [] for mt in point}
    for start in range(0, N_BOOTSTRAP, CHUNK):
        c = min(CHUNK, N_BOOTSTRAP - start)
        for mt in (False, True):
            w = [rng.multinomial(len(x), np.full(len(x), 1 / len(x)), size=c) for x in sets[mt]]
            boots[mt].append(did(mt, *w))
        print(f"  grid bootstrap {start + c}/{N_BOOTSTRAP}", end="\r")
    boots = {mt: np.concatenate(v, 0) for mt, v in boots.items()}
    print()

    rows = []
    for j, col in enumerate(cols):
        metric, weighting = col.split("__")
        row = {"combo": col, "metric": metric, "weighting": weighting}
        for b in BENCHMARKS:
            for m in models:
                row[f"mean_{b}__{P.label(m)}"] = float(V[b][m][:, j].mean())
        for mt, tag in ((False, "raw"), (True, "matched")):
            s = boots[mt][:, j]
            lo, hi = np.percentile(s, (2.5, 97.5))
            row[tag], row[f"{tag}_lo"], row[f"{tag}_hi"] = point[mt][j], lo, hi
            row[f"{tag}_sd"] = s.std(ddof=1)
            row[f"{tag}_z"] = point[mt][j] / row[f"{tag}_sd"]
        # percent of the unmatched DiD that survives length matching; display only, whole
        # percents (raw and matched keep full precision)
        row["retained_pct"] = 100 * abs(row["matched"] / row["raw"])
        row["significant"] = excludes_zero(row["matched_lo"], row["matched_hi"])
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["retained_pct"] = summary.retained_pct.round().astype("Int64")
    # the target's columns above are unlabeled; each comparison model gets labeled columns
    items = {}
    for comp in P.comparisons:
        res = comparison_items(P, comp, runs_dir, keep8, keep1)
        if res is not None:
            items[comp["label"]] = res
            for k, v in did_columns(comp["label"], *res).items():
                summary[k] = v
    # a contrast is one comparison minus another on the same items; with the same tokenizer
    # (two checkpoints of one model) the reference cancels exactly
    for con in P.contrasts:
        if con["of"] in items and con["minus"] in items:
            (a1, b1), (a2, b2) = items[con["of"]], items[con["minus"]]
            for k, v in did_columns(con["label"], a1 - a2, b1 - b2).items():
                summary[k] = v
    summary_for_csv(P, summary).to_csv(P.work_dir / "proxy_grid_summary.csv", index=False)
    print(f"wrote {P.work_dir / 'proxy_grid_summary.csv'}")

    write_tables(P, summary, len(keep8), freq_range)
    write_report(P, section(P, summary))


def summary_for_csv(P, s: pd.DataFrame) -> pd.DataFrame:
    """The summary as it is shared: every column names its model, and the unmatched means and
    spreads, which the report does not use and which differ from its matched numbers, are left
    out (2026-10-23). Columns: DiD, CI_low/CI_high (95% bootstrap), z, significant (CI excludes
    0) per model, length-matched; z_unmatched and retained_pct for the target only."""
    t = P.label(P.target)
    out = s.drop(columns=[c for c in s.columns if c.startswith("mean_")]
                 + ["raw", "raw_lo", "raw_hi", "raw_sd", "matched_sd"])
    target = {"matched": f"DiD__{t}", "matched_lo": f"CI_low__{t}", "matched_hi": f"CI_high__{t}",
              "matched_z": f"z__{t}", "significant": f"significant__{t}", "raw_z": f"z_unmatched__{t}"}
    # comparison models' columns already carry their label: matched__X, matched_z__X
    others = {c: c.replace("matched_z__", "z__").replace("matched__", "DiD__")
              for c in out.columns if c.startswith("matched") and "__" in c}
    out = out.rename(columns=target | others)
    first = ["combo", "metric", "weighting", *target.values(), "retained_pct"]
    return out[first + [c for c in out.columns if c not in first]]


def fmt_ci(r) -> str:
    return f"{r.matched:+.4f} [{r.matched_lo:+.4f}, {r.matched_hi:+.4f}]"


def z_str(z: float, digits: int) -> str:
    """z, or an em dash where it is undefined (a combination with no spread)."""
    return "—" if pd.isna(z) else f"{z:+.{digits}f}"


def row_cells(r) -> str:
    """The columns every grid table shares: DiD, z, retained."""
    return (
        f"{fmt_ci(r)}{' *' if r.significant else ''} | {z_str(r.matched_z, 2)} | "
        + ("—" if pd.isna(r.retained_pct) else f"{r.retained_pct}%")
    )


def write_tables(P, s: pd.DataFrame, n_matched: int, freq_range: tuple) -> None:
    """One table per core metric, every weighting as a row, in a file of its own."""
    by = s.set_index("combo")
    L = [
        "# Proxy-metric grid: one table per core metric",
        "",
        f"Generated by `scripts/run_proxy_grid.py`; do not edit. Target {P.label(P.target)},",
        f"reference {P.label(P.reference)}, length-matched GSM8K vs GSM1k ({n_matched} questions",
        "each). Every metric points the way surprise does, so a negative DiD means the target",
        "finds GSM8K less surprising than the reference does: the direction exposure predicts.",
        "",
        "- **DiD [95% CI]**: length-matched difference of differences, with its bootstrap CI;",
        "  `*` marks a CI that excludes zero. In the core metric's own units.",
        "- **z**: DiD divided by its bootstrap standard deviation; comparable across tables.",
        "- **retained**: matched DiD as a share of the unmatched one; low means length drove it.",
        "",
        "## What each weighting puts weight on",
        "",
        "The score of a question is the weighted average of the core metric over its text units,",
        "so only the relative size of the weights inside one question matters. A unit is a stretch",
        "of text both models' tokenizers cut at its two ends, so the two models are scored on the",
        "same pieces of text; see `metrics/proxy_grid.py` for how tokens combine into a unit.",
        "",
        *weight_guide(*freq_range),
        "",
    ]
    for m in pg.METRICS:
        L += [
            f"## {METRIC_LABEL[m]}",
            "",
            "| weighting | DiD [95% CI] | z | retained |",
            "|---|---|---|---|",
            *(f"| {WEIGHT_NAME[w]} | {row_cells(by.loc[f'{m}__{w}'])} |" for w in pg.WEIGHTINGS),
            "",
        ]
    path = P.work_dir / "proxy_grid_tables.md"
    path.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {path}")


def section(P, s: pd.DataFrame) -> list[str]:
    grid = s
    n = len(grid)
    toward = grid[grid.significant & (grid.matched < 0)].sort_values("matched_z")
    n_away = int((grid.significant & (grid.matched > 0)).sum())
    by_w = grid.groupby("weighting").matched_z.median().sort_values()
    by_m = grid.groupby("metric").matched_z.median().sort_values()
    # how much of the spread in z across the grid goes with the weighting, the core metric,
    # and their combination (a two-way decomposition of the table of z). A metric whose row
    # has an undefined z (top-1 miss on Min-K%++'s units: always 1 for both models, so
    # no spread) is left out.
    zt = grid.pivot(index="metric", columns="weighting", values="matched_z").dropna().to_numpy()
    n_undefined = int(grid.matched_z.isna().sum())
    dev = zt - zt.mean()
    m_eff = zt.mean(axis=1, keepdims=True) - zt.mean()
    w_eff = zt.mean(axis=0, keepdims=True) - zt.mean()
    total = (dev**2).sum()
    share_m = 100 * (m_eff**2).sum() * zt.shape[1] / total
    share_w = 100 * (w_eff**2).sum() * zt.shape[0] / total
    tgt = P.prose(P.target)
    # the prose below relies on these
    assert by_w.index[0] == "expert_disagreement", by_w
    assert share_m > 2 * share_w, "the prose says the metric matters far more than the weighting"
    assert by_m.index[-1] == "entropy" and by_m.iloc[-1] > 0 > by_m.iloc[:-1].max(), by_m

    L = [
        f"**{len(toward)} of {n}** combinations put {tgt} on the exposure side with a CI that",
        "excludes zero, and "
        + (f"**{n_away}** put it on the *other* side just as firmly." if n_away
           else "**none** is significant in the other direction."),
        "",
        "**What is measured matters more than which units are weighted.** Of the spread in *z*",
        f"across the grid, the core metric accounts for {share_m:.0f}%, the weighting for",
        f"{share_w:.0f}%, and their combination for the rest"
        + (f" ({n_undefined} combination with no spread left out)" if n_undefined else "")
        + ". Median *z* per core metric: "
        + ", ".join(f"{METRIC_LABEL[m]} {v:+.1f}" for m, v in by_m.items())
        + "; per weighting: "
        + ", ".join(f"{WEIGHT_LABEL[w]} {v:+.1f}" for w, v in by_w.items())
        + ". Entropy, which looks only at how spread the model's prediction is and not at the",
        "text that came, is the only metric that leans away from exposure.",
        "",
    ]
    if len(toward):
        L += [
            f"### Combinations on the exposure side{f' (top {TOP})' if len(toward) > TOP else ''}",
            "",
            "| core metric | weighting | DiD [95% CI] | z | retained |",
            "|---|---|---|---|---|",
        ]
        for _, r in toward.head(TOP).iterrows():
            L.append(
                f"| {METRIC_LABEL[r.metric]} | {WEIGHT_LABEL[r.weighting]} | {row_cells(r)} |"
            )
        L.append("")
    L += [
        "*Retained* is the matched DiD's share of the raw one: how much survives the length control.",
        "Above 100% means the raw DiD was the smaller one: length was hiding part of the effect.",
        "",
        "### The whole grid",
        "",
        "Length-matched *z*; `*` marks a CI that excludes zero. Weightings: p and 1−p are the",
        "model's probability of the unit and its complement; H and 1−H its normalized entropy;",
        "freq and 1−freq the unit's share of all units; gauss favours units near the question's",
        "typical loss.",
        "",
        # eleven columns overflow the page at body size
        "```{=latex}",
        r"\begingroup\footnotesize\setlength{\tabcolsep}{3pt}",
        "```",
        "",
        "| | " + " | ".join(WEIGHT_LABEL[w] for w in pg.WEIGHTINGS) + " |",
        # pandoc sizes wide pipe-table columns by their dashes: give the labels room
        "|" + "-" * 16 + "|------" * len(pg.WEIGHTINGS) + "|",
    ]
    by = grid.set_index("combo")
    for m in pg.METRICS:
        cells = []
        for w in pg.WEIGHTINGS:
            r = by.loc[f"{m}__{w}"]
            cells.append(f"{z_str(r.matched_z, 1)}{'*' if r.significant else ''}")
        L.append(f"| {METRIC_LABEL[m]} | " + " | ".join(cells) + " |")
    L += [
        "",
        "```{=latex}",
        r"\endgroup",
        "```",
        "",
        "",
    ]
    return L


def write_report(P, lines: list[str]) -> None:
    """The grid section, written to the report path in configs/panel.json."""
    P.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {P.report}")


if __name__ == "__main__":
    main()
