"""GSM8K train as a control: is the target's familiarity specific to the test questions, and
which measurement detects a known exposure best?

The train and test splits come from the same source and style, and no train question repeats
a test one. Every proxy-grid combination (see run_proxy_grid.py) is run as a length-matched
difference of differences, target minus reference, on five comparisons:

  test  vs GSM1k        the grid's own comparison, here on the three-set frequency pool
  test  vs train        within GSM8K: anything left is specific to the test questions
  train vs GSM1k        is the target as familiar with GSM8K's train questions?
  test  vs train half A ranking: which measurement separates train from test most clearly
  train half B vs GSM1k confirmation, on questions the ranking never saw

The two halves are a fixed random split of the train questions, so ranking and confirmation
share no question.

Writes every number to <work-dir>/train_grid_summary.csv. The report has no section of its own
for it (removed by request, 2026-10-22); the findings quote the train replication from this file.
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
from metrics.calibration import BOOTSTRAP_SEED, N_BOOTSTRAP, length_matched_indices  # noqa: E402
from scoring.base import results_path  # noqa: E402

SETS = ("gsm8k", "gsm1k", "gsm8k_train")
NAME = {"gsm8k": "GSM8K test", "gsm1k": "GSM1k", "gsm8k_train": "GSM8K train",
        "train_a": "GSM8K train half A", "train_b": "GSM8K train half B"}
COMPARISONS = [
    ("gsm8k", "gsm1k"),
    ("gsm8k", "gsm8k_train"),
    ("gsm8k_train", "gsm1k"),
    ("gsm8k", "train_a"),
    ("train_b", "gsm1k"),
]
CHUNK = 500


def label(a: str, b: str) -> str:
    return f"{NAME[a]} vs {NAME[b]}"


def grid_scores(P) -> dict:
    """{(model, set): per-item scores for every grid combination}, with the train split also
    cut into two fixed random halves, train_a and train_b."""
    models = [P.target, P.reference]
    items = {s: pg.load_items(s) for s in SETS}
    tables = {}
    for s in SETS:
        runs = [pg.read_run(results_path(m, s, "raw")) for m in models]
        for m, df, units in zip(models, runs, pg.common_units(*runs)):
            tables[(m, s)] = pg.unit_table(df, units, items[s].question.to_dict())
    G = {}
    for m in models:
        # one frequency pool over all three sets, so a unit weighs the same in every comparison
        freq = pg.unit_frequency([tables[(m, s)] for s in SETS])
        for s in SETS:
            g = pg.grid_run(tables[(m, s)], freq, items[s].n_bytes.to_dict())
            G[(m, s)] = g.set_index("item_id").sort_index()
        print(f"  grid: {P.label(m)}")
    ids = G[(P.target, "gsm8k_train")].index.to_numpy()
    order = np.random.default_rng(BOOTSTRAP_SEED).permutation(len(ids))
    halves = {"train_a": np.sort(ids[order[: len(ids) // 2]]), "train_b": np.sort(ids[order[len(ids) // 2:]])}
    for m in models:
        for h, keep in halves.items():
            G[(m, h)] = G[(m, "gsm8k_train")].loc[keep]
    return G


def grid_compare(P, G: dict, a: str, b: str, rng) -> pd.DataFrame:
    """Length-matched DiD of set a against set b for every combination, as in run_proxy_grid,
    with each model's own gap (its mean on a minus its mean on b) kept beside it."""
    T, R = P.target, P.reference
    cols = pg.COMBOS
    for s in (a, b):
        assert G[(T, s)].index.equals(G[(R, s)].index), f"{s}: models scored different items"
    ka, kb = length_matched_indices(G[(T, a)].n_bytes.to_numpy(float), G[(T, b)].n_bytes.to_numpy(float))
    x = {(m, s): G[(m, s)][cols].to_numpy(float) for m in (T, R) for s in (a, b)}
    da, db = x[(T, a)] - x[(R, a)], x[(T, b)] - x[(R, b)]
    sets = {False: (da, db), True: (da[ka], db[kb])}
    point, boot = {}, {}
    for mt, (u, v) in sets.items():
        point[mt] = u.mean(0) - v.mean(0)
        draws = []
        for start in range(0, N_BOOTSTRAP, CHUNK):
            c = min(CHUNK, N_BOOTSTRAP - start)
            wu = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=c)
            wv = rng.multinomial(len(v), np.full(len(v), 1 / len(v)), size=c)
            draws.append(wu @ u / len(u) - wv @ v / len(v))
        boot[mt] = np.concatenate(draws)
    lo, hi = np.percentile(boot[True], (2.5, 97.5), axis=0)
    sd = boot[True].std(axis=0, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = point[True] / sd
        retained = 100 * np.abs(point[True] / point[False])
    # display only, whole percents (raw and matched keep full precision); undefined where
    # the raw DiD is zero
    retained = pd.array(np.round(np.where(np.isfinite(retained), retained, np.nan)), dtype="Int64")
    return pd.DataFrame({
        "comparison": label(a, b),
        "combo": cols,
        "metric": [c.split("__")[0] for c in cols],
        "weighting": [c.split("__")[1] for c in cols],
        "n_matched": len(ka),
        f"gap__{P.label(T)}": x[(T, a)][ka].mean(0) - x[(T, b)][kb].mean(0),
        f"gap__{P.label(R)}": x[(R, a)][ka].mean(0) - x[(R, b)][kb].mean(0),
        "raw": point[False],
        "matched": point[True],
        "matched_lo": lo,
        "matched_hi": hi,
        "matched_sd": sd,
        "matched_z": z,
        "retained_pct": retained,
        "significant": (lo > 0) | (hi < 0),
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    panel_mod.add_args(ap)
    P = panel_mod.load(ap.parse_args())

    G = grid_scores(P)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    grid = pd.concat([grid_compare(P, G, a, b, rng) for a, b in COMPARISONS], ignore_index=True)
    grid.to_csv(P.work_dir / "train_grid_summary.csv", index=False)
    print(f"wrote {P.work_dir / 'train_grid_summary.csv'}")


if __name__ == "__main__":
    main()
