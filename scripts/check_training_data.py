"""Are benchmark questions in public training corpora? Exact-span counts via the infini-gram API.

For every question, the first SPAN_WORDS words are counted in each corpus index (exact token
match, so a copy with different quotes or spacing is missed: the counts are lower bounds).
The Pile predates GSM8K (2021) and GSM1k (2024), so its hits measure how often a span is a
stock phrase rather than a copied question. Rows (one per question and index) accumulate in
results/training_data_hits.csv: a rerun only sends the searches that are missing or failed,
so it also retries failures. Prints a summary of everything in the file.

    .venv-ref/bin/python scripts/check_training_data.py --sets gsm8k_test gsm1k gsm8k_train
"""

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
API = "https://api.infini-gram.io/"
SPAN_WORDS = 15
INDEXES = {  # infini-gram index: what it stands for here
    "v4_olmo-mix-1124_llama": "OLMo-2 stage 1 (before mid-training)",
    # all OLMo-2 data incl. Dolmino mid-training and the 13B Instruct post-training mix, which
    # the 1B base model did not see: an upper bound for OLMo-2 1B after mid-training
    "v4_olmo-2-1124-13b-instruct_llama": "OLMo-2 all data (after mid-training, upper bound)",
    "v4_rpj_llama_s4": "RedPajama (source of TinyLlama's SlimPajama)",
    "v4_dclm-baseline_llama": "DCLM-Baseline (DCLM-1B's main data)",
    "v4_piletrain_llama": "The Pile (2020, before GSM8K: control)",
}
SETS = {"gsm8k_test": "gsm8k_test.jsonl", "gsm1k": "gsm1k_test.jsonl", "gsm8k_train": "gsm8k_train.jsonl"}


def count(index: str, query: str) -> int:
    body = json.dumps({"index": index, "query_type": "count", "query": query}).encode()
    for attempt in range(5):
        try:
            req = urllib.request.Request(API, body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return int(json.load(r)["count"])
        except Exception:
            time.sleep(2 * (attempt + 1))
    return -1  # failed after retries


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    ap.add_argument("--indexes", nargs="+", default=list(INDEXES), choices=list(INDEXES))
    args = ap.parse_args()
    out = ROOT / "results" / "training_data_hits.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["set", "item_id", "index", "span", "count"])
    done = set(map(tuple, old.loc[old["count"] >= 0, ["set", "item_id", "index"]].to_numpy()))
    jobs = []
    for name in args.sets:
        for line in (ROOT / "data" / SETS[name]).read_text(encoding="utf-8").split("\n"):
            if line:
                r = json.loads(line)
                span = " ".join(r["question"].split()[:SPAN_WORDS])
                jobs += [(name, r["item_id"], idx, span) for idx in args.indexes if (name, r["item_id"], idx) not in done]
    print(f"{len(jobs)} searches to send ({len(done)} already in {out.name})", flush=True)
    rows = []
    with ThreadPoolExecutor(4) as pool:
        for n, (job, c) in enumerate(zip(jobs, pool.map(lambda j: count(j[2], j[3]), jobs)), 1):
            rows.append((*job, c))
            if n % 2000 == 0 or n == len(jobs):  # save as it goes, so an interrupted run resumes
                new = pd.DataFrame(rows, columns=["set", "item_id", "index", "span", "count"])
                keep = old[~old.set_index(["set", "item_id", "index"]).index.isin(new.set_index(["set", "item_id", "index"]).index)]
                pd.concat([keep, new], ignore_index=True).to_csv(out, index=False)
                print(f"  {n}/{len(jobs)}", flush=True)
    df = pd.read_csv(out)
    print(f"{out}: {len(df)} rows, {int((df['count'] < 0).sum())} failed")
    g = df[df["count"] >= 0].groupby(["index", "set"])["count"]
    summary = pd.DataFrame({"questions found": g.apply(lambda c: int((c > 0).sum())), "questions": g.size()})
    summary["share"] = (100 * summary["questions found"] / summary["questions"]).round(1)
    summary = summary.reset_index()
    summary["index"] = summary["index"].map(INDEXES)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
