"""Multiplicity checks for the manuscript: how many grid combinations survive each correction.

GSM8K (K2-Horizon-0.9B against DCLM-1B, GSM8K test against GSM1k, length-matched): the grid's
bootstrap is reproduced from results/runs/proxy_grid_per_item.parquet with the same matching, seed
and draw order as scripts/run_proxy_grid.py (asserted against results/proxy_grid_summary.csv).
Survivors are counted under Benjamini-Hochberg (valid under independence or positive dependence)
and the Westfall-Young single-step max-T, which takes its critical value from the joint bootstrap
and so uses the actual dependence between the 98 defined combinations.

SWE-bench: Benjamini-Hochberg within each model's 92 combinations (rank left out), a combination
counted when it survives under both tail bounds with the same sign (z_A, z_B in the DiD CSVs of
scripts/run_swebench_did.py).

    .venv-ref/bin/python scripts/run_multiplicity.py
"""

import sys
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from metrics import proxy_grid as pg  # noqa: E402
from metrics.calibration import BOOTSTRAP_SEED, N_BOOTSTRAP, length_matched_indices  # noqa: E402

TARGET, REFERENCE = "IFM/K2-Horizon-0.9B", "TRI-ML/DCLM-1B"
CHUNK = 500  # as in run_proxy_grid.py: the draw order must match to reproduce its bootstrap
Q = 0.05
SWE_MODELS = ["glm-5.3", "kimi-k3.1-pro", "qwen36-35b-a3b", "k2-horizon-mova"]


def p_two_sided(z: np.ndarray) -> np.ndarray:
    return np.array([erfc(abs(v) / sqrt(2)) for v in z])


def step_up(p: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Hochberg step-up at level q."""
    m = len(p)
    order = np.argsort(p)
    ok = p[order] <= q * np.arange(1, m + 1) / m
    keep = np.zeros(m, bool)
    if ok.any():
        keep[order[: ok.nonzero()[0].max() + 1]] = True
    return keep


def gsm8k() -> None:
    d = pd.read_parquet(ROOT / "results" / "runs" / "proxy_grid_per_item.parquet")
    V, nb = {}, {}
    for b in ("gsm8k", "gsm1k"):
        for m in (TARGET, REFERENCE):
            sub = d[(d.model_id == m) & (d.benchmark == b)].sort_values("item_id")
            V[b, m] = sub[pg.COMBOS].to_numpy(float)
            nb.setdefault(b, sub.n_bytes.to_numpy(float))
    keep8, keep1 = length_matched_indices(nb["gsm8k"], nb["gsm1k"])
    d8, d1 = V["gsm8k", TARGET] - V["gsm8k", REFERENCE], V["gsm1k", TARGET] - V["gsm1k", REFERENCE]
    sets = {False: (d8, d1), True: (d8[keep8], d1[keep1])}
    a, b = sets[True]
    point = a.mean(0) - b.mean(0)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boots = []
    for start in range(0, N_BOOTSTRAP, CHUNK):
        c = min(CHUNK, N_BOOTSTRAP - start)
        for mt in (False, True):
            w = [rng.multinomial(len(x), np.full(len(x), 1 / len(x)), size=c) for x in sets[mt]]
            if mt:
                boots.append(w[0] @ a / len(a) - w[1] @ b / len(b))
    boots = np.concatenate(boots, 0)
    sd = boots.std(0, ddof=1)
    defined = sd > 0
    z = np.where(defined, point / np.where(defined, sd, 1), np.nan)

    ref = pd.read_csv(ROOT / "results" / "proxy_grid_summary.csv").set_index("combo")["z__K2-Horizon-0.9B"]
    assert np.allclose(z[defined], ref.loc[np.array(pg.COMBOS)[defined]].to_numpy(), atol=1e-9), "bootstrap not reproduced"

    zd, names = z[defined], np.array(pg.COMBOS)[defined]
    p = p_two_sided(zd)
    m = len(p)
    t_max = np.abs((boots[:, defined] - point[defined]) / sd[defined]).max(1)
    crit = np.quantile(t_max, 1 - Q)
    n_bh = int(step_up(p, Q).sum())
    z_of = lambda pv: np.sqrt(2) * _erfcinv(pv)  # noqa: E731  two-sided p -> critical |z|
    rows = pd.DataFrame([  # critical |z| of each rejection region on this data
        ("nominal, normal p < 0.05", z_of(Q), int((p < Q).sum())),
        ("Benjamini-Hochberg", z_of(n_bh * Q / m) if n_bh else np.nan, n_bh),
        ("max-T (Westfall-Young)", crit, int((np.abs(zd) > crit).sum())),
    ], columns=["method", "critical_abs_z", "survivors"])
    print(f"GSM8K, K2-Horizon-0.9B vs DCLM-1B: {m} defined combinations, z reproduced exactly")
    print(rows.to_string(index=False, float_format="%.2f"))
    print("  survivors of max-T: " + ", ".join(names[np.abs(zd) > crit]))
    rows.to_csv(ROOT / "results" / "multiplicity_summary.csv", index=False)  # read by plot_manuscript_figures.py


def _erfcinv(y: float) -> float:
    lo, hi = 0.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if erfc(mid) > y else (lo, mid)
    return (lo + hi) / 2


def swebench() -> None:
    print("SWE-bench, BH at 5% within 92 combinations, same sign under both tail bounds: toward / opposite")
    for meas in ("swebench_verified_patch", "swebench_verified"):
        for model in SWE_MODELS:
            d = pd.read_csv(ROOT / "results" / "api_runs" / f"{model}__{meas}__did_vs_TRI-ML_DCLM-1B.csv")
            d = d[d.metric != "rank"].dropna(subset=["z_A", "z_B"])
            same = np.sign(d.z_A.to_numpy()) == np.sign(d.z_B.to_numpy())
            p = np.where(same, np.maximum(p_two_sided(d.z_A.to_numpy()), p_two_sided(d.z_B.to_numpy())), 1.0)
            keep = step_up(p, Q)
            toward = int((keep & (d.z_A.to_numpy() < 0)).sum())
            print(f"  {meas:24s} {model:16s} {toward} / {int(keep.sum()) - toward}   (of {len(d)})")


if __name__ == "__main__":
    gsm8k()
    swebench()
