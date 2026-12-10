"""Firecrawl corpus collector (REST, stdlib only). Needs FIRECRAWL_API_KEY.

Credit discipline: hard --max-calls cap (default 500 of our 10,000-credit
budget allocation of 2,000), cache by URL, polite sleep between calls.
Every scraped page stores provenance: url, domain, fetched_at, http status.

CLI:
    export FIRECRAWL_API_KEY=fc-...
    python3 -m extractkit.scrape --urls urls.txt --out data/raw --max-calls 500
urls.txt: one URL per line (# comments allowed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.firecrawl.dev/v2/scrape"


def scrape_url(url: str, api_key: str, timeout: int = 60, retries: int = 4) -> dict:
    body = json.dumps({"url": url, "formats": ["markdown"], "onlyMainContent": False}).encode()
    delay = 5.0
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            API, data=body, method="POST",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            if e.code in (429, 502, 503) and attempt < retries:
                time.sleep(delay)
                delay *= 3
                continue
            raise


def main() -> None:
    from .env import load_env
    load_env()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--urls", required=True)
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--max-calls", type=int, default=500)
    ap.add_argument("--sleep", type=float, default=1.0)
    args = ap.parse_args()

    key = os.environ.get("FIRECRAWL_API_KEY")
    if not key:
        raise SystemExit("FIRECRAWL_API_KEY not set (claim Firecrawl credits first)")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    urls = [u.strip() for u in open(args.urls, encoding="utf-8")
            if u.strip() and not u.strip().startswith("#")]

    calls = ok = cached = failed = 0
    for url in urls:
        digest = hashlib.sha256(url.encode()).hexdigest()[:16]
        dest = out / f"{digest}.json"
        if dest.exists():
            cached += 1
            continue
        if calls >= args.max_calls:
            print(f"max-calls cap reached ({args.max_calls}); stopping")
            break
        calls += 1
        try:
            data = scrape_url(url, key)
            markdown = (data.get("data") or {}).get("markdown", "")
            meta = (data.get("data") or {}).get("metadata", {})
            record = {
                "url": url,
                "domain": urllib.parse.urlparse(url).netloc,
                "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "markdown": markdown,
                "metadata": meta,
                "source": "firecrawl-v2-scrape",
            }
            dest.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
            ok += 1
            print(f"[{calls}] OK {url} ({len(markdown)} chars)")
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
            failed += 1
            print(f"[{calls}] FAIL {url}: {e}")
        time.sleep(args.sleep)

    print(f"done: {ok} scraped, {cached} cached, {failed} failed, {calls} API calls used")


if __name__ == "__main__":
    main()
