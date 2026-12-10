"""Score a benchmark file with a model config and write per-token Parquet + run metadata."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scoring.base import SCHEMA, SCORER_VERSION, results_path  # noqa: E402
from scoring.device_utils import memory_report  # noqa: E402
from scoring.hf_scorer import HFScorer  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def package_versions() -> dict:
    import importlib

    versions = {"python": platform.python_version(), "pandas": pd.__version__}
    # datasets and open_lm are absent from some venvs by design
    for name in ("torch", "transformers", "datasets", "open_lm"):
        try:
            versions[name] = importlib.import_module(name).__version__
        except (ImportError, AttributeError):
            versions[name] = None
    return versions


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--items", default="data/gsm8k_test.jsonl")
    p.add_argument("--manifest", default="data/gsm8k_test_manifest.json")
    p.add_argument("--out", default=None, help="defaults to results/runs/<run_name or model>__<benchmark>__<view>.parquet")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--progress-every", type=int, default=100)
    args = p.parse_args()

    cfg = json.loads((ROOT / args.config).read_text())
    items = read_jsonl(ROOT / args.items)
    if args.limit:
        items = items[: args.limit]
    manifest = json.loads((ROOT / args.manifest).read_text())

    # run_name keeps two revisions of one model apart (e.g. OLMo-2 before/after mid-training)
    out = Path(args.out) if args.out else results_path(
        cfg.get("run_name", cfg["model_id"]), items[0]["benchmark"], cfg.get("prompt_view", "raw")
    )
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)

    prev = pd.read_parquet(out) if out.exists() else None
    if prev is not None:
        done = set(prev["item_id"].unique())
        items = [i for i in items if i["item_id"] not in done]
        print(f"resuming: {len(done)} items already in {out.name}, {len(items)} to go")
    if not items:
        print("nothing to do")
        return

    scorer = HFScorer(cfg)
    # skipped and recorded: items longer than a fixed context (DCLM-1B: 2,048 tokens), and items
    # whose bytes the tokens cannot reproduce because the tokenizer normalizes the text to NFC
    ctx, too_long, unaligned = cfg.get("context_length"), [], []
    for i in items:
        ids, _, _, token_bytes = scorer._tokenize(i["question"])
        if b"".join(token_bytes) != i["question"].encode("utf-8"):
            unaligned.append(i["item_id"])
        elif ctx and len(ids) + 1 > ctx:
            too_long.append(i["item_id"])
    items = [i for i in items if i["item_id"] not in set(too_long + unaligned)]
    print(f"skipping {len(too_long)} items over the context ({ctx}), {len(unaligned)} not byte-reproducible")
    print(f"device_used: {scorer.device}, dtype: {cfg['dtype']}, n_real_vocab: {scorer.n_real}")
    print(f"context token: {scorer.context_token!r} (id {scorer.context_token_id})")

    start = datetime.now(timezone.utc)
    t0 = time.time()
    rows, per_item_s = [], []

    def save() -> pd.DataFrame:
        """Everything scored so far, written whole via a temp file: a crash or power loss
        costs at most one progress interval, and a rerun resumes from what is saved."""
        df = pd.DataFrame(rows).astype(SCHEMA)[list(SCHEMA)]
        if prev is not None:
            df = pd.concat([prev, df], ignore_index=True)
        tmp = out.with_suffix(".tmp.parquet")
        df.to_parquet(tmp, index=False)
        tmp.replace(out)
        return df

    for n, item in enumerate(items, 1):
        t_item = time.time()
        rows.extend(scorer.score([item]))
        per_item_s.append(time.time() - t_item)
        if n % args.progress_every == 0 or n == len(items):
            rate = (time.time() - t0) / n
            print(f"  {n}/{len(items)} items, {rate:.3f} s/item, eta {(len(items) - n) * rate / 60:.1f} min")
            save()
    wall = time.time() - t0
    end = datetime.now(timezone.utc)

    df = save()

    meta_path = out.with_suffix(".metadata.json")
    meta = {
        "scorer_version": SCORER_VERSION,
        "backend": "hf",
        "model_config_file": args.config,
        "model_config": cfg,
        "revision": cfg["revision"],
        "device_used": scorer.device,
        "dtype": cfg["dtype"],
        "n_real_vocab": scorer.n_real,
        "context_token": scorer.context_token,
        "context_token_id": scorer.context_token_id,
        "items_file": args.items,
        "dataset_revision": manifest["dataset_revision"],
        "dataset_manifest_sha256": hashlib.sha256(
            (ROOT / args.manifest).read_bytes()
        ).hexdigest(),
        "dataset_jsonl_sha256": manifest["jsonl_sha256"],
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip(),
        "package_versions": package_versions(),
        "start_time": start.isoformat(),
        "end_time": end.isoformat(),
        "wall_time_s": round(wall, 2),
        "s_per_item_mean": round(wall / len(items), 4),
        "n_items_this_run": len(items),
        "skipped_over_context": too_long,
        "skipped_not_byte_reproducible": unaligned,
        "n_items_total": int(df["item_id"].nunique()),
        "n_tokens_this_run": len(rows),
        "n_tokens_total": int(len(df)),
        "n_scored_tokens_total": int(df["is_scored"].sum()),
        "peak_memory_mb": memory_report(scorer.device),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"\nwrote {out} ({len(df)} rows, {df['item_id'].nunique()} items)")
    print(f"wall_time_s: {wall:.1f}, s/item: {wall / len(items):.3f}")
    print(f"metadata: {meta_path}")
    for k, v in meta["peak_memory_mb"].items():
        print(f"{k}: {v:.2f} MB" if isinstance(v, float) else f"{k}: {v}")


if __name__ == "__main__":
    main()
