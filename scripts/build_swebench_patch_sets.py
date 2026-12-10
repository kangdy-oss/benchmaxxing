"""Issue + gold patch texts for the answer-familiarity measurement (Verified and its control).

Each text is the issue exactly as scored before, a blank line, then the fix as a git diff:

    <issue, trailing newlines stripped>\\n\\n<patch>

Only the patch is scored; `score_from` is its first byte, and `n_bytes` its length (what the
length matching balances). The same rule makes the patch on both sides, since Verified's gold
patch and a control PR's diff come in different shapes: keep the non-test .py files (SWE-bench's
gold patches are almost only these: 344 of Verified's 345 GitHub-repository files), drop git's
`index` lines (absent from SWE-bench's patches). A control issue is left out when no resolving
change was found, when the PR merged more than a day from the issue's closing, or when nothing
is left after the filter. Django is left out as everywhere else.

    .venv-ref/bin/python scripts/build_swebench_patch_sets.py verified
    .venv-ref/bin/python scripts/build_swebench_patch_sets.py control   # after fetch_control_patches.py
"""

import hashlib
import json
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST_DIRS = {"test", "tests", "testing"}


def is_test(path: str) -> bool:
    parts = path.split("/")
    name = parts[-1]
    return bool(TEST_DIRS & set(parts[:-1])) or name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"


def fix_part(diff: str) -> tuple[str, list[str]]:
    """The non-test .py file blocks of a git diff, without index lines, and their paths."""
    blocks = re.split(r"(?m)^(?=diff --git )", diff)
    keep, files = [], []
    for b in blocks:
        m = re.match(r"diff --git a/(\S+) b/(\S+)", b)
        if not m or not m.group(2).endswith(".py") or is_test(m.group(2)):
            continue
        keep.append("".join(line for line in b.splitlines(keepends=True) if not line.startswith("index ")))
        files.append(m.group(2))
    return "".join(keep), files


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def main() -> None:
    which = sys.argv[1]
    if which == "verified":
        src = [r for r in read(ROOT / "data" / "swebench_verified.jsonl") if not r["source_id"].startswith("django__")]
        diffs = {r["item_id"]: r["answer"] for r in src}
        dropped = {}
    else:
        src = read(ROOT / "data" / "swebench_control.jsonl")
        prs = {r["item_id"]: r for r in read(ROOT / "data" / "swebench_control_prs.jsonl")}
        diffs, dropped = {}, {"no_resolving_change": 0, "merge_far_from_closing": 0}
        for r in src:
            p = prs[r["item_id"]]
            if not p["diff"]:
                dropped["no_resolving_change"] += 1
            elif abs(p["gap_s"]) > 86400:
                dropped["merge_far_from_closing"] += 1
            else:
                diffs[r["item_id"]] = p["diff"]
    bench = f"swebench_{which}_patch"
    rows, dropped["no_py_fix_left"] = [], 0
    for r in src:
        if r["item_id"] not in diffs:
            continue
        patch, files = fix_part(diffs[r["item_id"]])
        if not patch:
            dropped["no_py_fix_left"] += 1
            continue
        head = r["question"].rstrip("\n") + "\n\n"
        text = head + patch
        rows.append({"item_id": r["item_id"], "benchmark": bench, "split": r["split"], "source_id": r["source_id"],
                     "question": text, "answer": None, "files": files, "score_from": len(head.encode()),
                     "n_bytes": len(patch.encode()), "n_chars": len(patch),
                     "sha256": hashlib.sha256(text.encode()).hexdigest()})
    out = ROOT / "data" / f"{bench}.jsonl"
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    out.write_text(body, encoding="utf-8")
    manifest = {"dataset_revision": f"{bench}, built {date.today()}", "built": str(date.today()),
                "source": "data/swebench_verified.jsonl answers" if which == "verified" else "data/swebench_control_prs.jsonl",
                "form": "issue.rstrip('\\n') + '\\n\\n' + patch; only the patch (from score_from) is scored",
                "patch_rule": "non-test .py file blocks, git index lines dropped",
                "n_items": len(rows), "dropped": dropped,
                "jsonl_sha256": hashlib.sha256(body.encode()).hexdigest()}
    (ROOT / "data" / f"{bench}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
