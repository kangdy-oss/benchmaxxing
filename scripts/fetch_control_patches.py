"""The code change that resolved each control issue, from GitHub, for the gold-patch measurement.

Per issue, the issue timeline (REST, unauthenticated: 60 calls an hour) names the pull requests
that referenced it. The resolving one is the merged PR in the same repository whose merge time is
closest to the issue's closing; its .diff is fetched (github.com, not the rate-limited API).
Without a merged PR, the commit named by the closing event is used; without either, the issue is
recorded as unresolved and later left out. Raw diffs are cached per issue, so a rerun resumes;
splitting test files from the fix is scripts/build_swebench_patch_sets.py's job.

    .venv-ref/bin/python -u scripts/fetch_control_patches.py
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "swebench_control_prs.jsonl"
API = "https://api.github.com"


def get(url: str, **kw) -> requests.Response:
    for attempt in range(6):
        r = requests.get(url, timeout=60, **kw)
        if r.status_code in (403, 429) and r.headers.get("X-RateLimit-Remaining") == "0":
            wait = int(r.headers["X-RateLimit-Reset"]) - time.time() + 5
            print(f"  rate limit: waiting {wait / 60:.0f} min", flush=True)
            time.sleep(max(wait, 5))
            continue
        if r.status_code >= 500:
            time.sleep(30 * (attempt + 1))
            continue
        r.raise_for_status()
        return r
    r.raise_for_status()
    return r


def ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def resolve(issue_url: str) -> dict:
    repo, num = issue_url.split("github.com/")[1].split("/issues/")
    events = get(f"{API}/repos/{repo}/issues/{num}/timeline", params={"per_page": 100},
                 headers={"Accept": "application/vnd.github+json"}).json()
    closed = [e for e in events if e.get("event") == "closed"]
    t_close = ts(closed[-1]["created_at"]) if closed else None
    prs = {}
    for e in events:
        src = (e.get("source") or {}).get("issue") or {}
        pr = src.get("pull_request") or {}
        same_repo = src.get("html_url", "").startswith(f"https://github.com/{repo}/pull/")
        if e.get("event") == "cross-referenced" and same_repo and pr.get("merged_at"):
            prs[src["html_url"]] = ts(pr["merged_at"])
    if prs:
        ref = min(prs, key=lambda u: abs(prs[u] - t_close) if t_close else 0)
        gap = prs[ref] - t_close if t_close else None  # seconds from the merge to the closing
        return {"source": "pr", "ref": ref, "gap_s": gap, "diff": get(ref + ".diff").text}
    sha = next((e["commit_id"] for e in reversed(closed) if e.get("commit_id")), None)
    if sha:
        ref = f"https://github.com/{repo}/commit/{sha}"
        return {"source": "commit", "ref": ref, "gap_s": 0, "diff": get(ref + ".diff").text}
    return {"source": None, "ref": None, "gap_s": None, "diff": None}


def main() -> None:
    items = [json.loads(line) for line in (ROOT / "data" / "swebench_control.jsonl").read_text().split("\n") if line]
    done = set()
    if OUT.exists():
        done = {json.loads(line)["item_id"] for line in OUT.read_text().split("\n") if line.strip()}
    todo = [i for i in items if i["item_id"] not in done]
    print(f"{len(todo)} to fetch ({len(done)} cached)", flush=True)
    for n, it in enumerate(todo, 1):
        try:
            r = resolve(it["url"])
        except requests.RequestException as e:
            sys.exit(f"{it['item_id']}: {e!r}; rerun to resume")
        with OUT.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"item_id": it["item_id"], "issue_url": it["url"], **r}) + "\n")
        if n % 20 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)} {time.strftime('%H:%M')}", flush=True)
        time.sleep(1)


if __name__ == "__main__":
    main()
