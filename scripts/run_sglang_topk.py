"""All 99 grid combinations for a model on the lab server, from its top-k prompt log-probs.

The OpenAI-compatible /v1/completions caps alternatives at 5 (42 combinations). The same
server's SGLang /generate returns the top k of every prompt position for k up to at least
10,000. The full vocabulary is out of reach: about 6 MB per
position. Each response is reduced on arrival to per-position sums over the top k, and the raw
response is dropped:

    lp, rank within the top k (0 = outside), M = sum p, A1 = sum p log p, A2 = sum p (log p)^2,
    the 1st and the k-th log-prob.

The tail, 1 - M, is unknown beyond its mass, so every quantity that needs the whole vocabulary
is computed twice, for two opposite ways the tail can lie:
  * A, concentrated: the tail in as few tokens as the ranks allow (each at most the k-th
    probability). The lowest entropy the top k allow;
  * B, spread: the tail split evenly over the rest of the vocabulary. The highest entropy.
Each scenario is a complete distribution consistent with the top k, in the shape
metrics.proxy_grid reads, so the grid is computed on both. Entropy's truth lies between them;
the spread, the Min-K%++ score and the rank of a token outside the top k need not (that rank
can be anything from k+1 to the vocabulary size), so A and B show how far the tail can move a
result, not a guaranteed bound. The vocabulary size is not served
(/get_model_info answers Unauthorized); it is taken as 1 + the largest token id seen in any
top-k list, a lower bound, recorded as unverified.

No BOS: the server prepends none, so position 0 has no log-prob and is not scored. The exception
is k2-horizon-mova, whose server prepends its BOS: that is the project's rule (env/README.md
section 4), so it is kept as context and the text's first token is scored. A benchmark
whose items carry `score_from` (a byte offset: the gold patch after its issue) is scored from
there on: the heavy request starts one token before it (logprob_start_len; the server leaves
the first returned position empty), so only those positions cross the slow link. Scores here
use the model's own tokens as units; the difference of differences against a reference and a
control is a later step. Not part of the report.

    .venv-ref/bin/python scripts/run_sglang_topk.py --model glm-5.3 --benchmark swebench
"""

import argparse
import os
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from metrics import proxy_grid as pg  # noqa: E402
from run_api_pilot import byte_spans  # noqa: E402

OUT = ROOT / "results" / "api_runs"
RUNS = ROOT / "results" / "runs"
SUM_KEYS = ["lp", "rank", "M", "A1", "A2", "top1", "lpk"]
PARSE = threading.Lock()  # one large response in memory at a time (the longest is ~500 MB at k=1000)


def post(url: str, body: dict, timeout: int) -> requests.Response:
    for attempt in range(5):
        try:
            r = requests.post(url, json=body, timeout=(30, timeout))  # (connect, read)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            err = e
            time.sleep(10 * (attempt + 1))
    raise err


def score_starts(benchmark: str) -> dict:
    """Byte offset each item is scored from (0 unless its record has `score_from`)."""
    path = ROOT / "data" / f"{benchmark}_test.jsonl"
    path = path if path.exists() else ROOT / "data" / f"{benchmark}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
    return {r["item_id"]: r.get("score_from", 0) for r in rows}


def fetch_one(url: str, model: str, item: str, text: str, k: int, score_from: int = 0) -> dict:
    """Token texts (a cheap request) and per-position top-k sums (the heavy one)."""
    base = {"model": model, "text": text, "sampling_params": {"max_new_tokens": 1, "temperature": 1.0},
            "return_logprob": True, "logprob_start_len": 0}
    try:
        toks = post(url, {**base, "top_logprobs_num": 0, "return_text_in_logprobs": True}, 600).json()
        toks = toks["meta_info"]["input_token_logprobs"]
        # a server that prepends the model's BOS (k2-horizon-mova's) returns it as token 0, which is
        # not in the text: it stays as context (env/README.md section 4) and is dropped from the output
        bos = toks[0][2] if toks[0][2].startswith("<|") and toks[0][2].endswith("|>") and not text.startswith(toks[0][2]) else None
        skip = int(bos is not None)
        start = 0
        if score_from:  # the first token starting at or after score_from, less one (left empty)
            spans = byte_spans([t[2] for t in toks[skip:]], text, item)
            start = next(i for i, (b, _) in enumerate(spans) if b >= score_from) - 1 + skip
        r = post(url, {**base, "logprob_start_len": start, "top_logprobs_num": k}, 3600)
        with PARSE:
            m = r.json()["meta_info"]
            del r
            ids = [t[1] for t in m["input_token_logprobs"]]
            assert ids == [t[1] for t in toks][start:], "the two requests tokenized differently"
            out = {"ids": [t[1] for t in toks], "texts": [t[2] for t in toks],
                   **{key: [None] * (start + 1) for key in SUM_KEYS}, "max_id": 0}
            for (lp, tid, _), top in zip(m["input_token_logprobs"][1:], m["input_top_logprobs"][1:]):
                tl = np.array([c[0] for c in top], float)
                tids = [c[1] for c in top]
                assert len(tl) == k and np.all(np.diff(tl) <= 1e-6), "top-k missing or unsorted"
                p = np.exp(tl)
                out["lp"].append(lp)
                out["rank"].append(tids.index(tid) + 1 if tid in tids else 0)
                out["M"].append(float(p.sum()))
                out["A1"].append(float((p * tl).sum()))
                out["A2"].append(float((p * tl**2).sum()))
                out["top1"].append(float(tl[0]))
                out["lpk"].append(float(tl[-1]))
                out["max_id"] = max(out["max_id"], max(tids))
            del m
        return {**{key: v[skip:] for key, v in out.items() if key != "max_id"}, "max_id": out["max_id"], "bos": bos}
    except (requests.RequestException, KeyError, ValueError, AssertionError) as e:
        return {"error": repr(e)}


def fetch(url: str, model: str, benchmark: str, k: int, workers: int, only: set | None = None) -> Path:
    """Cache every item's sums; a rerun fetches only what is missing or failed."""
    path = OUT / f"{model}__{benchmark}__top{k}.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").split("\n"):
            try:  # a line cut short by a crash or power loss is fetched again
                r = json.loads(line) if line else {"error": "blank"}
            except ValueError:
                continue
            if "error" not in r:
                done[r["item_id"]] = r
    items, starts = pg.load_items(benchmark).question, score_starts(benchmark)
    if only is not None:  # e.g. the items a reference could score: the rest cannot enter a comparison
        items = items[items.index.isin(only)]
    # longest first, so the memory peak comes while nothing else is cached
    todo = sorted((i for i in items.index if i not in done), key=lambda i: -len(items[i]))
    print(f"{model} {benchmark}: {len(todo)} to fetch ({len(done)} cached), k={k}", flush=True)
    t0, streak = time.time(), 0
    with ThreadPoolExecutor(workers) as pool:
        # cached as each finishes: one slow response must not hold back the items done after it
        futures = {pool.submit(fetch_one, url, model, i, items[i], k, starts[i]): i for i in todo}
        for n, fut in enumerate(as_completed(futures), 1):
            i, r = futures[fut], fut.result()
            done[i] = {"item_id": i, **r}
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(done[i]) + "\n")
            streak = streak + 1 if "error" in r else 0
            if streak >= 20:  # the server or the tailnet is down: stop instead of retrying for days
                pool.shutdown(wait=False, cancel_futures=True)
                sys.exit(f"20 items in a row failed, last: {r['error'][:200]}; rerun once the server answers")
            if n % 50 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  {(time.time() - t0) / 60:.0f} min", flush=True)
    # rewrite once: one line per item, sorted, failures kept so the assert below names one
    path.write_text("".join(json.dumps(done[i]) + "\n" for i in sorted(done)), encoding="utf-8")
    failed = [i for i, r in done.items() if "error" in r]
    assert not failed, f"{len(failed)} items failed, e.g. {done[failed[0]]}; rerun to retry"
    return path


def tail_stats(s: pd.DataFrame, V: int, k: int, scenario: str) -> pd.DataFrame:
    """Per position: sum_v p log p, its variance and the rank, with the tail placed per scenario."""
    lp, M, A1, A2, lpk = (s[c].to_numpy(float) for c in ("lp", "M", "A1", "A2", "lpk"))
    outside = s["rank"].to_numpy() == 0
    pt = np.where(outside, np.exp(lp), 0.0)  # an outside actual token is a known part of the tail
    rest = np.clip(1 - M - pt, 0, None)
    n_rest = V - k - outside
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(outside, pt * lp, 0.0)
        t2 = np.where(outside, pt * lp**2, 0.0)
        if scenario == "A":
            pk = np.exp(lpk)
            q = np.minimum(np.floor(rest / pk), n_rest)
            r = np.clip(rest - q * pk, 0, None)
            lr = np.where(r > 0, np.log(r), 0.0)
            t1 = t1 + q * pk * lpk + r * lr
            t2 = t2 + q * pk * lpk**2 + r * lr**2
            rank_out = k + 1 + q + (r > pt)
        else:
            each = np.where(rest > 0, np.log(rest / n_rest), 0.0)
            t1 = t1 + rest * each
            t2 = t2 + rest * each**2
            rank_out = k + 1 + np.where(rest / n_rest > pt, n_rest, 0)
    mean = A1 + t1
    var = np.clip(A2 + t2 - mean**2, 1e-12, None)
    rank = np.where(outside, rank_out, s["rank"].to_numpy())
    return pd.DataFrame({"vocab_logprob_mean": mean, "vocab_logprob_var": var, "target_rank": rank})


def build_runs(path: Path, model: str, benchmark: str, k: int) -> tuple[dict, dict]:
    """The cached sums -> two token runs (scenarios A, B) in metrics.proxy_grid's shape."""
    questions = pg.load_items(benchmark).question
    rows, max_id, bos = [], 0, set()
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line:
            continue
        r = json.loads(line)
        max_id = max(max_id, r["max_id"])
        bos.add(r.get("bos"))
        spans = byte_spans(r["texts"], questions[r["item_id"]], r["item_id"])
        for pos, (start, end) in enumerate(spans):
            rows.append([r["item_id"], pos, start, end, *(r[key][pos] for key in SUM_KEYS)])
    s = pd.DataFrame(rows, columns=["item_id", "position", "byte_start", "byte_end", *SUM_KEYS])
    s = s[s.lp.notna()].sort_values(["item_id", "position"]).reset_index(drop=True)
    s = s.astype({key: float for key in SUM_KEYS})  # position 0's None left them object
    V = max_id + 1
    runs = {}
    for sc in ("A", "B"):
        df = pd.concat([s[["item_id", "position", "byte_start", "byte_end"]],
                        pd.DataFrame({"logprob": s.lp, "is_scored": True, "vocab_logprob_max": s.top1}),
                        tail_stats(s, V, k, sc)], axis=1)
        df.insert(0, "benchmark", benchmark)
        df.insert(0, "model_id", model)
        runs[sc] = df[pg.TOKEN_COLUMNS]
        runs[sc].attrs["n_vocab"] = V
    counts = {"positions": len(s), "outside_top_k": int((s["rank"] == 0).sum()),
              "tail_mass_median": float(np.median(1 - s.M)), "tail_mass_p99": float(np.quantile(1 - s.M, 0.99)),
              "vocab_size_lower_bound": V}
    assert len(bos) == 1, f"BOS on some items only: {bos}"
    return runs, counts, bos.pop()


def grid(run: pd.DataFrame, benchmark: str) -> pd.DataFrame:
    """Per-item scores on all 99 combinations, the model's own tokens as units."""
    items = pg.load_items(benchmark)
    units, _ = pg.common_units(run, run)
    u = pg.unit_table(run, units, items.question.to_dict())
    with np.errstate(divide="ignore", invalid="ignore"):
        g = pg.grid_run(u, pg.unit_frequency([u]), items.n_bytes.to_dict())
    assert len(g) == run.item_id.nunique(), f"{run.item_id.nunique() - len(g)} items lost every position"
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model name as the server lists it")
    ap.add_argument("--benchmark", required=True, help="data/<benchmark>_test.jsonl or data/<benchmark>.jsonl")
    ap.add_argument("--k", type=int, default=1000, help="alternatives per position")
    ap.add_argument("--url", default=os.environ.get("LAB_SERVER", "http://localhost:8000") + "/generate",
                    help="endpoint; the server base URL comes from $LAB_SERVER")
    ap.add_argument("--workers", type=int, default=4, help="concurrent requests; the server is shared")
    ap.add_argument("--items-in", default=None, help="a run parquet: fetch only the items it scored")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)

    only = set(pd.read_parquet(args.items_in, columns=["item_id"]).item_id) if args.items_in else None
    path = fetch(args.url, args.model, args.benchmark, args.k, args.workers, only)
    runs, counts, bos = build_runs(path, args.model, args.benchmark, args.k)
    stem = f"{args.model}__{args.benchmark}__top{args.k}"
    meta = {
        "model": args.model, "url": args.url, "date": datetime.now(timezone.utc).isoformat(),
        "request": {"top_logprobs_num": args.k, "temperature": 1.0,
                    "logprob_start_len": "one token before score_from" if any(score_starts(args.benchmark).values()) else 0},
        "served_revision": "unverified", "served_dtype": "unverified",
        "n_real_vocab": counts["vocab_size_lower_bound"],
        "n_real_vocab_note": "unverified: 1 + the largest token id seen in any top-k list",
        "bos": f"{bos}, prepended by the server: the text's first token is scored" if bos else "none: position 0 unscored",
        "counts": counts,
        "packages": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "pandas": pd.__version__, "requests": requests.__version__},
    }
    summary = []
    for sc, run in runs.items():
        run.to_parquet(RUNS / f"{stem}__tail{sc}.parquet", index=False)
        (RUNS / f"{stem}__tail{sc}.metadata.json").write_text(json.dumps({**meta, "tail": sc}, indent=2) + "\n")
        g = grid(run, args.benchmark)
        g.to_csv(OUT / f"{stem}__tail{sc}__per_item.csv", index=False)
        summary.append(g[pg.COMBOS].mean().rename(f"tail{sc}"))
    s = pd.concat(summary, axis=1)
    s["spread"] = (s.tailA - s.tailB).abs()
    s.to_csv(OUT / f"{stem}__summary.csv")
    print(json.dumps(counts, indent=1))
    print(s.round(4).to_string())
    print(f"wrote {OUT}/{stem}__*, {RUNS}/{stem}__tail*.parquet")


if __name__ == "__main__":
    main()
