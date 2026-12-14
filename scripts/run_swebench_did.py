"""Difference of differences for SWE-bench Verified against its control, server model vs reference.

    DiD = (T_verified - T_control) - (R_verified - R_control)

T is a lab-server model scored by scripts/run_sglang_topk.py (top-k log-probs, two tail
scenarios A and B); R is the reference scored on the Mac with its full vocabulary
(scripts/run_scoring.py). Same calibration as the GSM grid: both models on the text units they
share, length balanced by reweighting within deciles of the item's bytes (metrics/calibration.py),
10,000 bootstrap resamples, a combination significant when its 95% interval excludes zero.

Three rules specific to these runs, fixed before any comparison was computed:
  * Verified is restricted to its GitHub repositories: Django's tasks come from Trac in a form
    the control (recent GitHub issues) cannot reproduce;
  * units starting before byte --cut (80, about 20 tokens) are dropped from both models: with
    no beginning-of-text token those positions have almost no context and hold most of the
    probability outside the top k. Items that carry `score_from` (issue + gold patch, from
    scripts/build_swebench_patch_sets.py) are cut there instead: only the patch is scored, with
    the issue as its context;
  * the DiD is computed under tail scenarios A and B. A combination counts only if it is
    significant, in the same direction, under both. Rank with any weighting but p and
    Gaussian-NLL is left out: a token outside the top k can rank anywhere up to the vocabulary.
Issues longer than the reference's context were not scored by it and drop out of both models.

    .venv-ref/bin/python scripts/run_swebench_did.py --model glm-5.3
    .venv-ref/bin/python scripts/run_swebench_did.py --model glm-5.3 \
        --bench swebench_verified_patch --control swebench_control_patch
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from metrics import proxy_grid as pg  # noqa: E402
from metrics.calibration import BOOTSTRAP_SEED, N_BOOTSTRAP, balance, length_bins  # noqa: E402
from run_proxy_grid import did_columns  # noqa: E402

RUNS, OUT = ROOT / "results" / "runs", ROOT / "results" / "api_runs"
RANK_OUT = [f"rank__{w}" for w in pg.WEIGHTINGS if w not in ("probability", "gaussian_nll")]


def record_field(bench: str, field: str, default) -> pd.Series:
    path = ROOT / "data" / f"{bench}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
    return pd.Series({r["item_id"]: r.get(field, default) for r in rows})


def unit_tables(t_path: Path, r_path: Path, bench: str, items: list, cut: dict) -> tuple:
    """Both models' unit tables over the given items, units starting before each item's cut dropped."""
    T, R = pg.read_run(t_path), pg.read_run(r_path)
    nv_t, nv_r = T.attrs["n_vocab"], R.attrs["n_vocab"]
    T = T[T.item_id.isin(items)].reset_index(drop=True)
    R = R[R.item_id.isin(items)].reset_index(drop=True)
    T.attrs["n_vocab"], R.attrs["n_vocab"] = nv_t, nv_r
    ut, ur = pg.common_units(T, R)
    qs = pg.load_items(bench).question.to_dict()
    tt, tr = pg.unit_table(T, ut, qs), pg.unit_table(R, ur, qs)
    # the reference has every token (the target lacks position 0), so its starts decide the cut
    after = tr.byte_start.to_numpy() >= tr.item_id.map(cut).to_numpy()
    keep = set(zip(tr.item_id[after], tr.unit[after]))
    out = []
    for u in (tt, tr):
        attrs = u.attrs
        u = u[[k in keep for k in zip(u.item_id, u.unit)]].reset_index(drop=True)
        u.attrs = attrs
        out.append(u)
    return tuple(out)


def grid(u: pd.DataFrame, freq: dict, n_bytes: dict) -> pd.DataFrame:
    with np.errstate(divide="ignore", invalid="ignore"):
        g = pg.grid_run(u, freq, n_bytes)
    return g.sort_values("item_id").set_index("item_id")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="server model, as in its run files")
    ap.add_argument("--reference", default="TRI-ML/DCLM-1B")
    ap.add_argument("--bench", default="swebench_verified")
    ap.add_argument("--control", default="swebench_control")
    ap.add_argument("--k", type=int, default=1000)
    ap.add_argument("--cut", type=int, default=80, help="drop units starting before this byte")
    ap.add_argument("--exclude-prefix", default="django__", help="benchmark items left out, by source id")
    args = ap.parse_args()

    ref = args.reference.replace("/", "_")
    sets = {}
    for bench in (args.bench, args.control):
        r_path = RUNS / f"{ref}__{bench}__raw.parquet"
        ref_items = set(pd.read_parquet(r_path, columns=["item_id"]).item_id)
        sid = record_field(bench, "source_id", "")
        items = sorted(i for i in sid.index if i in ref_items and not sid[i].startswith(args.exclude_prefix))
        cut = record_field(bench, "score_from", None).fillna(args.cut).astype(int).to_dict()
        sets[bench] = {"r_path": r_path, "items": items, "cut": cut, "n_bytes": pg.load_items(bench).n_bytes.to_dict()}

    rows, counts = {}, {}
    for sc in ("A", "B"):
        U = {}
        for bench, s in sets.items():
            t_path = RUNS / f"{args.model}__{bench}__top{args.k}__tail{sc}.parquet"
            U[bench] = unit_tables(t_path, s["r_path"], bench, s["items"], s["cut"])
        freq = pg.unit_frequency([U[b][0] for b in sets])
        G = {b: [grid(u, freq, sets[b]["n_bytes"]) for u in U[b]] for b in sets}
        vb, vc = (G[b][0] for b in sets)
        for b in sets:  # items that lost every unit to the cut drop out of both models
            assert (G[b][0].index == G[b][1].index).all(), b
        nb_b, nb_c = (G[b][0].n_bytes.to_numpy(float) for b in sets)
        bins = length_bins(nb_b, nb_c)
        wb, wc = (w[0] for w in balance(np.ones((1, len(nb_b))), np.ones((1, len(nb_c))), bins))
        (Tb, Rb), (Tc, Rc) = ([g[pg.COMBOS].to_numpy(float) for g in G[b]] for b in sets)
        for name, x in (("Tb", Tb), ("Rb", Rb), ("Tc", Tc), ("Rc", Rc)):
            assert not np.isnan(x).any(), f"{sc}: NaN per-item scores in {name}"
        did = did_columns(sc, Tb - Rb, Tc - Rc, bins)
        rows[f"DiD_{sc}"], rows[f"z_{sc}"] = did[f"matched__{sc}"], did[f"matched_z__{sc}"]
        rows[f"sig_{sc}"] = did[f"significant__{sc}"]
        rows[f"T_term_{sc}"] = wb @ Tb - wc @ Tc
        if sc == "A":  # the reference does not depend on the scenario
            r = did_columns("R", Rb, Rc, bins)
            rows["R_term"], rows["R_term_z"] = r["matched__R"], r["matched_z__R"]
            # the length-balanced means behind the terms (the target's under A), for the figures
            rows["T_verified"], rows["T_control"] = wb @ Tb, wc @ Tc
            rows["R_verified"], rows["R_control"] = wb @ Rb, wc @ Rc
            # and the per-item scores those means average, T__<combo> and R__<combo>, with each
            # item's length and weight (weights sum to 1 within a set)
            per_item = pd.concat([
                G[b][0][pg.COMBOS].add_prefix("T__").join(G[b][1][pg.COMBOS].add_prefix("R__"))
                .assign(set=b, n_bytes=G[b][0].n_bytes, weight=w)
                for b, w in zip(sets, (wb, wc))])
            counts = {"verified_items": len(vb), "control_items": len(vc),
                      "effective_items": [round(1 / (w**2).sum()) for w in (wb, wc)]}

    t = pd.DataFrame(rows, index=pg.COMBOS)
    t.insert(0, "weighting", [c.split("__")[1] for c in t.index])
    t.insert(0, "metric", [c.split("__")[0] for c in t.index])
    same = np.sign(t.DiD_A) == np.sign(t.DiD_B)
    t["counted"] = t.sig_A & t.sig_B & same & ~t.index.isin(RANK_OUT)
    t["direction"] = np.where(~t.counted, "", np.where(t.DiD_A < 0, "toward exposure", "opposite"))
    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"{args.model}__{args.bench}__did_vs_{ref}"
    t.to_csv(OUT / f"{stem}.csv", index_label="combo")
    per_item.to_csv(OUT / f"{stem}__per_item.csv", float_format="%.6g")
    meta = {"model": args.model, "reference": args.reference, "k": args.k, "cut_bytes": args.cut,
            "exclude_prefix": args.exclude_prefix, "rank_left_out": RANK_OUT, **counts,
            "bootstrap": {"seed": BOOTSTRAP_SEED, "n": N_BOOTSTRAP},
            "date": datetime.now(timezone.utc).isoformat(),
            "packages": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}}
    (OUT / f"{stem}.metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(json.dumps(counts))
    for sc in ("A", "B"):
        sig, d = t[f"sig_{sc}"].astype(bool), t[f"DiD_{sc}"]
        print(f"scenario {sc}: significant toward exposure {int((sig & (d < 0)).sum())}, opposite {int((sig & (d > 0)).sum())} of 99")
    print(f"counted (both scenarios, same sign, rank's 7 out): toward exposure "
          f"{int((t.direction == 'toward exposure').sum())}, opposite {int((t.direction == 'opposite').sum())} of {99 - len(RANK_OUT)}")
    z = t.z_A.to_numpy().reshape(len(pg.METRICS), len(pg.WEIGHTINGS))
    mark = t.counted.to_numpy().reshape(z.shape)
    tab = pd.DataFrame([[f"{v:+.1f}{'*' if m else ''}" for v, m in zip(zr, mr)] for zr, mr in zip(z, mark)],
                       index=pg.METRICS, columns=pg.WEIGHTINGS)
    print(f"\nz under A (* counted)\n{tab.to_string()}\nwrote {OUT / stem}.csv")


if __name__ == "__main__":
    main()
