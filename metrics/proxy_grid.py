"""Proxy-metric grid: every (core metric x weighting) pair, one score per item.

Source: "Forecasting Downstream Performance of LLMs With Proxy Metrics", arXiv 2605.18607,
Table 1 and Appendix A.1. Each pair is their Eq. 1, a weighted mean over one item's units:

    score = sum_u m_u * w_u / sum_u w_u

Core metrics: the table's seven rows, with top-k expanded to k = 1, 2, 3, 5 as the paper
does (10 metrics), plus the Min-K%++ score (Zhang et al., arXiv 2404.02936, Eq. 3): how far
the actual token's log-probability falls from the mean log-probability the model expected at
that position, in standard deviations of that expectation, (log p - mu) / sigma. Weightings:
the paper's eight plus Min-K%++'s selection of the 10% lowest-scoring units. The cell
"Min-K%++ score x Min-K%++ 10%" is Min-K%++ itself (their Eq. 4: the mean over the selected
units), apart from the shared units and the sign below.

Units, not tokens. The two models cut the same text differently (the target splits " 16"
into " " + "16", the reference keeps " 16" whole), and a per-token average then compares
different things: the target's bare-space token alone drove most of the grid's
opposite-direction signals. So both models are scored on the same text units: a unit runs
between two byte positions where BOTH tokenizers put a boundary, and covers one or more
tokens of each model. Per unit:
  * surprise is the sum over its tokens, and probability their product: by the chain rule
    that is exactly the unit's own -log p and p;
  * the rank-based metrics, entropy and the Min-K%++ score have no exact unit form, so the
    unit takes its worst token: the largest rank, margin, wrong-confidence and entropy, and
    the lowest Min-K%++ score. A unit is a top-k miss if any token in it is;
  * frequency counts the unit's text, so both models weight a unit the same.

Sign: the paper orients every metric so higher = better model. Here every metric is
oriented as surprise, higher = less familiar, so a negative
difference of differences points toward exposure. Top-k accuracy and reciprocal rank
and the Min-K%++ score are therefore reported negated or as 1 - value; the rest already point
that way. For entropy that is this project's reading (lower entropy = the model is surer),
not the paper's.

Deviations from the paper, each forced by this project's setup:
  * the text is the raw benchmark question, not an expert's solution trajectory, and it
    is ~60 tokens, so the paper's "last 1,000 tokens" cut keeps everything;
  * scores are over text units shared by the two models (above), not over one model's tokens;
  * unit frequency is counted over BOTH benchmarks pooled, not per task, so a unit carries
    the same weight in GSM8K and GSM1K.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

METRICS = [
    "cross_entropy",
    "top1_miss",
    "top2_miss",
    "top3_miss",
    "top5_miss",
    "entropy",
    "rank",
    "one_minus_rr",
    "margin",
    "wrong_conf",
    "minkpp_score",
]
PAPER_WEIGHTINGS = [
    "uniform",
    "probability",
    "expert_disagreement",
    "entropy",
    "inverse_entropy",
    "frequency",
    "inverse_frequency",
    "gaussian_nll",
]
MIN_K_PP = 10
PROJECT_WEIGHTINGS = [f"min_k_pp_{MIN_K_PP}"]
WEIGHTINGS = PAPER_WEIGHTINGS + PROJECT_WEIGHTINGS
COMBOS = [f"{m}__{w}" for m in METRICS for w in WEIGHTINGS]

# display names, shared by the scripts that report the grid
METRIC_LABEL = {
    "cross_entropy": "cross-entropy",
    "top1_miss": "top-1 miss",
    "top2_miss": "top-2 miss",
    "top3_miss": "top-3 miss",
    "top5_miss": "top-5 miss",
    "entropy": "entropy",
    "rank": "rank",
    "one_minus_rr": "1 − recip. rank",
    "margin": "margin",
    "wrong_conf": "wrong-confidence",
    "minkpp_score": "Min-K%++ score",
}
WEIGHT_NAME = {
    "uniform": "uniform",
    "probability": "probability (p)",
    "expert_disagreement": "expert-disagreement (1−p)",
    "entropy": "entropy (H)",
    "inverse_entropy": "inverse entropy (1−H)",
    "frequency": "frequency",
    "inverse_frequency": "inverse frequency",
    "gaussian_nll": "Gaussian-NLL",
    f"min_k_pp_{MIN_K_PP}": f"Min-K%++ {MIN_K_PP}%",
}

def subset_size(n: int, k: int) -> int:
    """Units Min-K%++ keeps out of n: k% of them, rounded down, and at least one."""
    return max(1, int(n * k / 100))


def load_items(benchmark: str) -> pd.DataFrame:
    """A benchmark's questions and their byte lengths, indexed by item_id."""
    path = ROOT / "data" / f"{benchmark}_test.jsonl"
    if not path.exists():  # a benchmark built from another split is named after it: gsm8k_train
        path = ROOT / "data" / f"{benchmark}.jsonl"
    # split on "\n" only: str.splitlines() also breaks on U+2028 and kin inside a question
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
    return pd.DataFrame(rows).set_index("item_id")[["n_bytes", "question"]]


TOKEN_COLUMNS = [
    "model_id",
    "benchmark",
    "item_id",
    "position",
    "byte_start",
    "byte_end",
    "logprob",
    "is_scored",
    "vocab_logprob_mean",
    "vocab_logprob_var",
    "vocab_logprob_max",
    "target_rank",
]


def read_run(path: Path) -> pd.DataFrame:
    """Scored tokens of one run, sorted by item then position, plus its vocabulary size."""
    df = pd.read_parquet(path, columns=TOKEN_COLUMNS)
    df = df[df.is_scored].sort_values(["item_id", "position"]).reset_index(drop=True)
    assert df.target_rank.notna().all(), f"{path.name}: no target_rank; re-score with scorer >= 1.1.0"
    meta = json.loads(path.with_suffix(".metadata.json").read_text())
    df.attrs["n_vocab"] = meta["n_real_vocab"]
    return df


def common_units(a: pd.DataFrame, b: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Unit index of every token of two runs over the same items.

    A unit ends at each byte position where both runs have a token boundary, so every unit
    is covered by whole tokens of each run. Returns, per run, the unit number within its item.
    """
    ua, ub = np.empty(len(a), int), np.empty(len(b), int)
    ga, gb = a.groupby("item_id", sort=False).indices, b.groupby("item_id", sort=False).indices
    assert ga.keys() == gb.keys(), "the two runs scored different items"
    for item, ia in ga.items():
        ib = gb[item]
        ea, eb = a.byte_end.to_numpy()[ia], b.byte_end.to_numpy()[ib]
        shared = np.intersect1d(ea, eb)
        assert shared[-1] == ea[-1] == eb[-1], f"{item}: the runs end at different bytes"
        # each token belongs to the first shared boundary at or after its end
        ua[ia] = np.searchsorted(shared, ea, side="left")
        ub[ib] = np.searchsorted(shared, eb, side="left")
    return ua, ub


def unit_table(df: pd.DataFrame, units: np.ndarray, questions: dict) -> pd.DataFrame:
    """Collapse a run's tokens into the shared units (rules in the module docstring)."""
    lp = df.logprob.to_numpy(float)
    p = np.exp(lp)
    pmax = np.exp(df.vocab_logprob_max.to_numpy(float))
    rank = df.target_rank.to_numpy(float)
    tok = pd.DataFrame({
        "item_id": df.item_id.to_numpy(),
        "unit": units,
        "byte_start": df.byte_start.to_numpy(int),
        "byte_end": df.byte_end.to_numpy(int),
        "nll": -lp,
        "rank": rank,
        "margin": pmax - p,
        "wrong_conf": pmax * (rank > 1),
        # vocab_logprob_mean is sum_v p(v) log p(v) = -H; the paper divides by log |V|
        "entropy": -df.vocab_logprob_mean.to_numpy(float) / np.log(df.attrs["n_vocab"]),
        "z": (lp - df.vocab_logprob_mean.to_numpy(float)) / np.sqrt(df.vocab_logprob_var.to_numpy(float)),
    })
    u = tok.groupby(["item_id", "unit"], sort=False).agg(
        byte_start=("byte_start", "min"), byte_end=("byte_end", "max"), nll=("nll", "sum"),
        rank=("rank", "max"), margin=("margin", "max"), wrong_conf=("wrong_conf", "max"),
        entropy=("entropy", "max"), z=("z", "min"),
    ).reset_index()
    u["text"] = [
        questions[i].encode()[s:e].decode("utf-8", "replace")
        for i, s, e in zip(u.item_id, u.byte_start, u.byte_end)
    ]
    u.attrs = {"model_id": df.model_id.iloc[0], "benchmark": df.benchmark.iloc[0]}
    return u


def unit_metrics(u: pd.DataFrame) -> np.ndarray:
    """(n_units, len(METRICS)), surprise-oriented."""
    rank = u["rank"].to_numpy(float)
    cols = {
        "cross_entropy": u.nll.to_numpy(float),
        **{f"top{k}_miss": (rank > k).astype(float) for k in (1, 2, 3, 5)},
        "entropy": u.entropy.to_numpy(float),
        "rank": rank,
        "one_minus_rr": 1 - 1 / rank,
        "margin": u.margin.to_numpy(float),
        "wrong_conf": u.wrong_conf.to_numpy(float),
        # negated so that, like every other metric, higher = less familiar
        "minkpp_score": -u.z.to_numpy(float),
    }
    return np.column_stack([cols[m] for m in METRICS])


def unit_weights(u: pd.DataFrame, freq: dict) -> np.ndarray:
    """(n_units, len(WEIGHTINGS))."""
    nll = u.nll.to_numpy(float)
    p = np.exp(-nll)
    H = u.entropy.to_numpy(float)
    f = u.text.map(freq).to_numpy(float)
    items = u.item_id.to_numpy()

    g = pd.Series(nll).groupby(items)
    mu, sd = g.transform("mean").to_numpy(), g.transform(lambda s: s.std(ddof=0)).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        gauss = np.where(sd > 0, np.exp(-((nll - mu) ** 2) / (2 * sd**2)), 1.0)

    z = u.z.to_numpy(float)
    mink = np.zeros(len(u))
    for idx in pd.Series(np.arange(len(u))).groupby(items).indices.values():
        # the n_k units of the item with the lowest standardized log-prob
        mink[idx[np.argsort(z[idx], kind="stable")[: subset_size(len(idx), MIN_K_PP)]]] = 1.0

    cols = {
        "uniform": np.ones(len(u)),
        "probability": p,
        "expert_disagreement": 1 - p,
        "entropy": H,
        "inverse_entropy": 1 - H,
        "frequency": f,
        "inverse_frequency": 1 - f,
        "gaussian_nll": gauss,
        f"min_k_pp_{MIN_K_PP}": mink,
    }
    return np.column_stack([cols[w] for w in WEIGHTINGS])


def unit_frequency(tables: list[pd.DataFrame]) -> dict:
    """Share of all units with each text, pooled over the given unit tables."""
    texts = pd.concat([t.text for t in tables])
    return (texts.value_counts() / len(texts)).to_dict()


def weighted_means(items: np.ndarray, M: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-item Eq. 1 for every (metric, weighting): returns (item ids, (n_items, |COMBOS|))."""
    uniq, start = np.unique(items, return_index=True)
    order = np.argsort(start)
    uniq, start = uniq[order], start[order]
    num = np.add.reduceat(M[:, :, None] * W[:, None, :], start, axis=0)
    den = np.add.reduceat(W, start, axis=0)[:, None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        phi = num / den
    return uniq, phi.reshape(len(uniq), -1)


def grid_run(u: pd.DataFrame, freq: dict, n_bytes: dict) -> pd.DataFrame:
    """One row per item of one (model, benchmark) unit table, one column per combo."""
    items, phi = weighted_means(u.item_id.to_numpy(), unit_metrics(u), unit_weights(u, freq))
    out = pd.DataFrame(phi, columns=COMBOS)
    out.insert(0, "n_bytes", [n_bytes[i] for i in items])
    out.insert(0, "n_units", u.groupby("item_id", sort=False).size().loc[items].to_numpy())
    out.insert(0, "item_id", items)
    out.insert(0, "benchmark", u.attrs["benchmark"])
    out.insert(0, "model_id", u.attrs["model_id"])
    return out
