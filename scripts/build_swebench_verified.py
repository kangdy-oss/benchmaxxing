"""SWE-bench Verified as rows of the full SWE-bench test file.

Keeps, in order, the rows of data/swebench_test.jsonl whose source_id is in Verified's instance list
(data/swebench_subsets.json, taken from princeton-nlp/SWE-bench_Verified at the revision recorded
there). The output is byte-identical to the file the results were computed from.

    .venv-ref/bin/python scripts/build_swebench_verified.py
"""

import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    ids = set(json.loads((DATA / "swebench_subsets.json").read_text(encoding="utf-8"))["verified"]["instance_ids"])
    with (DATA / "swebench_test.jsonl").open(encoding="utf-8") as f:
        kept = [r for r in map(json.loads, f) if r["source_id"] in ids]
    assert len(kept) == len(ids), f"{len(ids) - len(kept)} Verified instances are missing from swebench_test.jsonl"
    with (DATA / "swebench_verified.jsonl").open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"wrote data/swebench_verified.jsonl ({len(kept)} items)")


if __name__ == "__main__":
    main()
