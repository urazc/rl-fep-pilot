"""
Collect candidate real pipeline bugs from GitHub issue trackers (first step of the T1.1 mining study).

Searches closed issues and merged pull requests in Stable-Baselines3, Gymnasium, CleanRL and RLlib for
keywords about observation processing, action decoding and return accounting, and writes one row per
candidate to mined_candidates.csv (repository, number, issue or PR, title, labels, dates, URL, the first
600 characters of the text). The rows are then read and classified by hand: is it a real bug, which
pipeline stage, did it raise an error, did it change the reported return, deployment-only or also training.

Needs a GitHub personal access token (no scopes needed for public repositories) in the GITHUB_TOKEN
environment variable; without one GitHub allows only 10 searches a minute and the script waits.
Usage:  python mine_bugs.py [OUT_CSV]
"""
import os, sys, time, csv, json, urllib.request, urllib.parse

REPOS = {
    "DLR-RM/stable-baselines3": "",
    "Farama-Foundation/Gymnasium": "",
    "vwxyzjn/cleanrl": "",
    "ray-project/ray": "label:rllib",
}
KEYWORDS = [
    "observation wrapper bug", "normalize observation", "VecNormalize", "frame stack", "FrameStack",
    "observation wrong", "action clip", "clip action", "rescale action", "unscale action", "action scaling",
    "action space bounds", "terminal observation", "reset observation", "stale observation",
    "episode return wrong", "reward wrapper bug", "TimeLimit truncation", "preprocess observation",
]
TOKEN = os.environ.get("GITHUB_TOKEN", "")


def search(q, page):
    url = "https://api.github.com/search/issues?" + urllib.parse.urlencode({"q": q, "per_page": 100, "page": page})
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                               **({"Authorization": f"Bearer {TOKEN}"} if TOKEN else {})})
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def main(out_csv):
    seen, rows = set(), []
    pause = 2.2 if TOKEN else 6.5          # stays under GitHub's search rate limit
    for repo, extra in REPOS.items():
        for kw in KEYWORDS:
            for kind in ["is:issue", "is:pr is:merged"]:
                q = f'repo:{repo} {kind} is:closed {extra} "{kw}"'.replace("  ", " ")
                page = 1
                while True:
                    try:
                        res = search(q, page)
                    except Exception as e:
                        print("retry after error:", e); time.sleep(60); continue
                    for it in res.get("items", []):
                        key = (repo, it["number"])
                        if key in seen: continue
                        seen.add(key)
                        rows.append(dict(repo=repo, number=it["number"], kind="pr" if "pull_request" in it else "issue",
                                         title=it["title"], labels=";".join(l["name"] for l in it.get("labels", [])),
                                         created=it["created_at"][:10], closed=(it.get("closed_at") or "")[:10],
                                         url=it["html_url"], keyword=kw,
                                         text=(it.get("body") or "")[:600].replace("\r", " ").replace("\n", " ")))
                    time.sleep(pause)
                    if len(res.get("items", [])) < 100 or page >= 3: break
                    page += 1
            print(repo, kw, "candidates so far:", len(rows), flush=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("wrote", len(rows), "candidates to", out_csv)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "mined_candidates.csv")
