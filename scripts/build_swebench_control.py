"""Control set for SWE-bench Verified: recent issues from the same GitHub repositories.

SWE-bench builds each task from a GitHub issue that a merged pull request resolved, and scores
its problem_statement, which is the issue's title, a newline, the body as GitHub stores it,
and a closing newline. The control takes issues from the same 11 GitHub repositories of
Verified, filed after the cutoff below, closed as completed with a linked pull request, and
writes them in the same form. Django (231 of Verified's 500) is left out: its tasks come from
Django's Trac, scraped from HTML in a form not reproduced here.

That the models never saw these issues rests on the date alone; their training cutoffs are
unverified. GitHub's search API is used unauthenticated (10 requests a minute).

    .venv-ref/bin/python scripts/build_swebench_control.py
"""

import argparse
import hashlib
import json
import time
from datetime import date
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
REPOS = ["astropy/astropy", "matplotlib/matplotlib", "mwaskom/seaborn", "pallets/flask", "psf/requests",
         "pydata/xarray", "pylint-dev/pylint", "pytest-dev/pytest", "scikit-learn/scikit-learn",
         "sphinx-doc/sphinx", "sympy/sympy"]


def search(query: str) -> list[dict]:
    items, page = [], 1
    while True:
        r = requests.get("https://api.github.com/search/issues",
                         params={"q": query, "per_page": 100, "page": page, "sort": "created", "order": "asc"},
                         headers={"Accept": "application/vnd.github+json"}, timeout=60)
        r.raise_for_status()
        d = r.json()
        assert not d["incomplete_results"], query
        items += d["items"]
        time.sleep(7)  # unauthenticated search: 10 a minute
        if len(items) >= d["total_count"]:
            return items
        page += 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-08-01")
    ap.add_argument("--stem", default="swebench_control")
    args = ap.parse_args()

    records, skipped = [], {"bot": 0, "empty_body": 0}
    for repo in REPOS:
        query = f"repo:{repo} is:issue is:closed reason:completed linked:pr created:>={args.since}"
        for it in search(query):
            if it["user"]["type"] != "User":
                skipped["bot"] += 1
                continue
            if not (it["body"] or "").strip():
                skipped["empty_body"] += 1
                continue
            q = it["title"] + "\n" + it["body"] + "\n"
            records.append({
                "item_id": f"{args.stem}_%04d" % len(records),
                "benchmark": args.stem, "split": "control",
                "source_id": f"{repo}#{it['number']}", "url": it["html_url"], "created_at": it["created_at"],
                "question": q, "answer": None,
                "n_chars": len(q), "n_bytes": len(q.encode("utf-8")),
                "sha256": hashlib.sha256(q.encode("utf-8")).hexdigest(),
            })
        print(f"{repo}: {sum(r['source_id'].startswith(repo + '#') for r in records)}", flush=True)

    path = ROOT / "data" / f"{args.stem}.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    manifest = {
        "dataset_revision": f"GitHub search, {date.today().isoformat()}",
        "built": date.today().isoformat(), "source": "GitHub search API, unauthenticated",
        "query": "repo:<repo> is:issue is:closed reason:completed linked:pr created:>=" + args.since,
        "repos": REPOS, "n_items": len(records), "skipped": skipped,
        "form": "title + '\\n' + body + '\\n', as SWE-bench's problem_statement",
        "jsonl_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "notes": ["Django left out: Trac, not GitHub", "unseen-by-the-models rests on the date; cutoffs unverified",
                  "issue bodies are as of the build date; edits after it are not tracked"],
    }
    (ROOT / "data" / f"{args.stem}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("n_items", "skipped")}))


if __name__ == "__main__":
    main()
