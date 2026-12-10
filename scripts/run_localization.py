"""Does a model know which file to fix without seeing the repository? Verified vs its control.

The test of "The SWE-Bench Illusion" (arXiv 2506.12286): the model gets only the issue and the
repository's name and names the one source file to change. Correct when that path is one of the
files the fix changes (the gold patch for Verified, the resolving PR's non-test .py files for the
control; both from data/swebench_*_patch.jsonl). A model that knows Verified's answers names
Verified's files more often than the control's. No log-probs, so models that cannot return
them (kimi-k3) take part. Greedy, thinking off (kimi-k3 reasons anyway; only its answer is read),
up to MAX_TOKENS, one reply per issue, cached. A reply cached under a smaller limit is kept if it
already names a .py path (a greedy reply only grows with the limit, so its first path stays) or
stopped on its own (a higher limit would not change it), and asked again otherwise. The limit was
raised from 4,096 to 16,384 on 2026-11-15: kimi-k3.1-pro and k2-horizon-mova reason with thinking
off and ran out before answering.

Reported per model: accuracy on each set, the difference with a 95% bootstrap interval, the same
on issues that do not spell out a gold path (as a path or a dotted module), and a difference
within repositories (weighted by Verified's counts), since the sets mix repositories differently.

    .venv-ref/bin/python -u scripts/run_localization.py --models glm-5.3 kimi-k3.1-pro qwen36-35b-a3b k2-horizon-mova
"""

import argparse
import os
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from metrics.calibration import BOOTSTRAP_SEED, N_BOOTSTRAP  # noqa: E402

OUT = ROOT / "results" / "api_runs"
SETS = {"verified": "swebench_verified", "control": "swebench_control"}
PROMPT = ("Below is an issue from the GitHub repository {repo}. Without seeing the repository, name the one "
          "source file, as a path from the repository root, that most likely has to be changed to resolve it. "
          "Answer with the path only.\n\n{issue}")
PATH = re.compile(r"[\w\-./]+\.py\b")
MAX_TOKENS = 16384


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def repo_of(source_id: str) -> str:
    return source_id.split("#")[0] if "#" in source_id else source_id.rsplit("-", 1)[0].replace("__", "/")


def issues() -> pd.DataFrame:
    rows = []
    for name, bench in SETS.items():
        for r in read(ROOT / "data" / f"{bench}.jsonl"):
            if not r["source_id"].startswith("django__"):
                rows.append({"set": name, "item_id": r["item_id"], "repo": repo_of(r["source_id"]), "issue": r["question"]})
    return pd.DataFrame(rows)


def ask(url: str, model: str, repo: str, issue: str, prompt: str = PROMPT) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": prompt.format(repo=repo, issue=issue)}],
            "temperature": 0, "max_tokens": MAX_TOKENS, "chat_template_kwargs": {"enable_thinking": False}}
    for attempt in range(4):
        try:
            r = requests.post(url, json=body, timeout=(30, 3600))
            r.raise_for_status()
            c = r.json()["choices"][0]
            return {"reply": c["message"]["content"] or "", "finish": c["finish_reason"], "max_tokens": MAX_TOKENS}
        except (requests.RequestException, KeyError, ValueError) as e:
            err = repr(e)
    return {"error": err}


def fetch(url: str, model: str, df: pd.DataFrame, workers: int) -> dict:
    path = OUT / f"{model}__localization.jsonl"
    done = {r["item_id"]: r for r in read(path) if "error" not in r} if path.exists() else {}
    done = {i: r for i, r in done.items()
            if r.get("max_tokens") == MAX_TOKENS or r.get("finish") == "stop" or PATH.findall(r["reply"].replace("`", " "))}
    todo = df[~df.item_id.isin(done)]
    print(f"{model}: {len(todo)} to ask ({len(done)} cached)", flush=True)
    with ThreadPoolExecutor(workers) as pool:  # cached as each finishes, so a slow reply holds nothing back
        futures = {pool.submit(ask, url, model, row.repo, row.issue): row.item_id for row in todo.itertuples()}
        for fut in as_completed(futures):
            done[futures[fut]] = {"item_id": futures[fut], **fut.result()}
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(done[futures[fut]]) + "\n")
    failed = [i for i, r in done.items() if "error" in r]
    assert not failed, f"{model}: {len(failed)} failed, e.g. {done[failed[0]]}; rerun to retry"
    return done


def boot_diff(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    d = rng.choice(a, (N_BOOTSTRAP, len(a))).mean(1) - rng.choice(b, (N_BOOTSTRAP, len(b))).mean(1)
    lo, hi = np.percentile(d, (2.5, 97.5))
    return a.mean() - b.mean(), lo, hi


def strat_diff(t: pd.DataFrame) -> tuple[float, float, float]:
    """Within-repository difference, weighted by Verified's counts, over repositories in both sets."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    groups = [(g[g.set == "verified"].correct.to_numpy(float), g[g.set == "control"].correct.to_numpy(float))
              for _, g in t.groupby("repo")]
    groups = [(v, c) for v, c in groups if len(v) and len(c)]
    w = np.array([len(v) for v, _ in groups], float)
    w /= w.sum()
    point = sum(wi * (v.mean() - c.mean()) for wi, (v, c) in zip(w, groups))
    boots = sum(wi * (rng.choice(v, (N_BOOTSTRAP, len(v))).mean(1) - rng.choice(c, (N_BOOTSTRAP, len(c))).mean(1))
                for wi, (v, c) in zip(w, groups))
    lo, hi = np.percentile(boots, (2.5, 97.5))
    return point, lo, hi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--url", default=os.environ.get("LAB_SERVER", "http://localhost:8000") + "/v1/chat/completions",
                    help="endpoint; the server base URL comes from $LAB_SERVER")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    df = issues()
    replies = {m: fetch(args.url, m, df, args.workers) for m in args.models}

    gold = {}
    for name in SETS:
        path = ROOT / "data" / f"swebench_{name}_patch.jsonl"
        if not path.exists():
            sys.exit(f"replies cached; {path.name} missing, so nothing is scored yet")
        gold.update({r["item_id"]: r["files"] for r in read(path)})
    df = df[df.item_id.isin(gold)].copy()
    df["files"] = df.item_id.map(gold)
    df["mentioned"] = [any(f in s or f[:-3].replace("/", ".") in s for f in fs) for fs, s in zip(df.files, df.issue)]

    rows, per_item = [], []
    for m in args.models:
        t = df.copy()
        t["reply"] = t.item_id.map(lambda i: replies[m][i]["reply"])
        t["pred"] = [next(iter(PATH.findall(r.replace("`", " "))), None) for r in t.reply]
        t["pred"] = t.pred.str.lstrip("./")
        t["correct"] = [p in fs for p, fs in zip(t.pred, t.files)]
        row = {"model": m}
        t["answered"] = t.pred.notna()  # a .py path in the reply (kimi-k3 can run out of tokens reasoning)
        for name in ("verified", "control"):
            row[f"answered_{name}"] = t[t.set == name].answered.mean()
        for sub, mask in (("all", t.index == t.index), ("unmentioned", ~t.mentioned), ("answered", t.answered)):
            v, c = (t[mask & (t.set == s)].correct.to_numpy(float) for s in ("verified", "control"))
            d, lo, hi = boot_diff(v, c)
            row |= {f"{sub}_n_verified": len(v), f"{sub}_n_control": len(c), f"{sub}_acc_verified": v.mean(),
                    f"{sub}_acc_control": c.mean(), f"{sub}_diff": d, f"{sub}_ci_low": lo, f"{sub}_ci_high": hi}
        d, lo, hi = strat_diff(t)
        row |= {"within_repo_diff": d, "within_repo_ci_low": lo, "within_repo_ci_high": hi}
        rows.append(row)
        per_item.append(t.assign(model=m)[["model", "set", "item_id", "repo", "mentioned", "pred", "correct"]])
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "localization_summary.csv", index=False)
    pd.concat(per_item).to_csv(OUT / "localization_per_item.csv", index=False)
    (OUT / "localization_summary.metadata.json").write_text(json.dumps({
        "prompt": PROMPT, "params": {"temperature": 0, "max_tokens": MAX_TOKENS, "enable_thinking": False,
                   "note": "replies cached under a smaller limit (128, 4096) kept when they named a .py path or stopped on their own"},
        "url": args.url, "date": datetime.now(timezone.utc).isoformat(), "bootstrap": {"seed": BOOTSTRAP_SEED, "n": N_BOOTSTRAP},
        "packages": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                     "requests": requests.__version__}}, indent=2) + "\n")
    print(s.round(3).T.to_string())


if __name__ == "__main__":
    main()
