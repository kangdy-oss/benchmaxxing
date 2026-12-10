"""Build a model-agnostic benchmark file, its manifest, and a 20-item fixture.

Questions are stored verbatim: no stripping, normalization, or case changes.

  python scripts/build_dataset_jsonl.py --dataset openai/gsm8k --config main \
      --benchmark gsm8k --stem gsm8k_test
  python scripts/build_dataset_jsonl.py --dataset ScaleAI/gsm1k \
      --benchmark gsm1k --stem gsm1k_test --compare-with data/gsm8k_test.jsonl
  python scripts/build_dataset_jsonl.py --dataset princeton-nlp/SWE-bench --benchmark swebench \
      --stem swebench_test --text-field problem_statement --answer-field patch --id-field instance_id
"""

import argparse
import collections
import hashlib
import json
import statistics
import unicodedata
import zlib
from datetime import date
from pathlib import Path

import datasets
from datasets import load_dataset
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
LONG_CHARS = 6000


def sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def stats(xs: list[int]) -> dict:
    return {
        "min": min(xs),
        "median": statistics.median(xs),
        "max": max(xs),
        "mean": round(statistics.mean(xs), 2),
    }


def quantiles(xs: list[int]) -> dict:
    s = sorted(xs)
    return {
        f"p{p}": s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))] for p in (5, 25, 50, 75, 95)
    }


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def dump_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--stem", required=True, help="file stem, e.g. gsm8k_test")
    ap.add_argument("--compare-with", default=None, help="other jsonl for the comparability section")
    ap.add_argument("--note", action="append", default=[], help="free-text note recorded in the manifest")
    ap.add_argument("--text-field", default="question", help="field holding the text to score")
    ap.add_argument("--answer-field", default="answer")
    ap.add_argument("--id-field", default=None, help="the dataset's own id, kept as source_id")
    args = ap.parse_args()

    jsonl = DATA / f"{args.stem}.jsonl"
    manifest_path = DATA / f"{args.stem}_manifest.json"
    fixture = DATA / f"{args.stem}_fixture20.jsonl"

    revision = HfApi().dataset_info(args.dataset).sha
    load_args = [args.dataset] + ([args.config] if args.config else [])
    ds = load_dataset(*load_args, split=args.split, revision=revision)
    print(f"dataset_revision: {revision}")
    print(f"n_items: {ds.num_rows}, fields: {ds.column_names}")

    records = []
    for i, row in enumerate(ds):
        q = row[args.text_field]
        qb = q.encode("utf-8")
        records.append(
            {
                "item_id": f"{args.benchmark}_{args.split}_%04d" % i,
                "benchmark": args.benchmark,
                "split": args.split,
                "dataset_revision": revision,
                "question": q,
                "answer": row[args.answer_field],
                **({"source_id": row[args.id_field]} if args.id_field else {}),
                "n_chars": len(q),
                "n_bytes": len(qb),
                "sha256": sha256_hex(qb),
                "zlib_bytes": len(zlib.compress(qb, 9)),
            }
        )

    dump_jsonl(jsonl, records)
    dump_jsonl(fixture, records[:20])

    chars = [r["n_chars"] for r in records]
    bytes_ = [r["n_bytes"] for r in records]

    by_hash = collections.defaultdict(list)
    for r in records:
        by_hash[r["sha256"]].append(r["item_id"])
    duplicate_groups = {h: ids for h, ids in by_hash.items() if len(ids) > 1}

    non_ascii = [r for r in records if not r["question"].isascii()]
    non_ascii_chars = collections.Counter(
        c for r in non_ascii for c in r["question"] if not c.isascii()
    )
    unusual_ws = collections.Counter(
        c
        for r in records
        for c in r["question"]
        if (c.isspace() or unicodedata.category(c) == "Zs") and c not in " \n"
    )
    longest = max(records, key=lambda r: r["n_chars"])

    manifest = {
        "created": date.today().isoformat(),
        "dataset": args.dataset,
        "config": args.config,
        "split": args.split,
        "benchmark": args.benchmark,
        "dataset_revision": revision,
        "datasets_version": datasets.__version__,
        "n_items": len(records),
        "fields_found_in_source": ds.column_names,
        "n_chars": stats(chars),
        "n_bytes": stats(bytes_),
        "empty_or_whitespace_only": [r["item_id"] for r in records if not r["question"].strip()],
        "duplicate_sha256_groups": duplicate_groups,
        "n_duplicate_groups": len(duplicate_groups),
        "non_ascii": {
            "n_questions": len(non_ascii),
            "example_item_ids": [r["item_id"] for r in non_ascii[:5]],
            "char_counts": {
                f"U+{ord(c):04X} {unicodedata.name(c, '?')}": n
                for c, n in non_ascii_chars.most_common()
            },
        },
        "whitespace": {
            "questions_with_crlf": sum("\r\n" in r["question"] for r in records),
            "questions_with_leading_ws": sum(
                r["question"][:1].isspace() for r in records if r["question"]
            ),
            "questions_with_trailing_ws": sum(
                r["question"][-1:].isspace() for r in records if r["question"]
            ),
            "unusual_whitespace_char_counts": {
                f"U+{ord(c):04X} {unicodedata.name(c, '?')}": n for c, n in unusual_ws.most_common()
            },
        },
        "longest_question": {"item_id": longest["item_id"], "n_chars": longest["n_chars"]},
        "any_question_over_6000_chars": any(c > LONG_CHARS for c in chars),
        "jsonl_file": jsonl.name,
        "jsonl_sha256": sha256_hex(jsonl.read_bytes()),
        "fixture_file": fixture.name,
        "fixture_n_items": 20,
    }
    if args.note:
        manifest["notes"] = args.note

    if args.compare_with:
        other_path = ROOT / args.compare_with
        other = read_jsonl(other_path)
        other_name = json.loads((other_path.parent / (other_path.stem + "_manifest.json")).read_text())[
            "benchmark"
        ]
        manifest["comparability"] = {
            "note": (
                "C3 (matched fresh control set) assumes the control is stylistically similar "
                "to the target benchmark. Descriptive only; no conclusion drawn here."
            ),
            "compared_with_file": other_path.name,
            args.benchmark: {
                "n_items": len(records),
                "n_chars": stats(chars) | quantiles(chars),
                "n_bytes": stats(bytes_) | quantiles(bytes_),
            },
            other_name: {
                "n_items": len(other),
                "n_chars": stats([r["n_chars"] for r in other]) | quantiles([r["n_chars"] for r in other]),
                "n_bytes": stats([r["n_bytes"] for r in other]) | quantiles([r["n_bytes"] for r in other]),
            },
        }

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
