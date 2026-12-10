"""URL discovery: scrape list/index pages, extract per-family target URLs.

Sources (v1 corpus, provenance recorded):
- product: books.toscrape.com (public scraping sandbox; clean product facts)
- job:     python.org/jobs (real, static job board)
- recipe:  minimalistbaker.com recipe index (real recipe blog)

CLI:
    python3 -m extractkit.discover --family product --limit 60 --out data/urls/product.txt
"""
from __future__ import annotations

import argparse
import re
import urllib.parse
from pathlib import Path

from .env import load_env
from .scrape import scrape_url

SOURCES = {
    "product": {
        "lists": [
            "https://books.toscrape.com/catalogue/page-1.html",
            "https://books.toscrape.com/catalogue/page-2.html",
            "https://books.toscrape.com/catalogue/page-3.html",
        ],
        "base": "https://books.toscrape.com/",
        "keep": lambda u: "/catalogue/" in u and "/category/" not in u and u.endswith("index.html") and "page-" not in u,
    },
    "job": {
        "lists": [
            "https://www.python.org/jobs/",
            "https://www.python.org/jobs/?page=2",
            "https://www.python.org/jobs/?page=3",
        ],
        "base": "https://www.python.org/jobs/",
        "keep": lambda u: bool(re.search(r"python\.org/jobs/\d+/?$", u)),
    },
    "recipe": {
        "lists": [
            "https://minimalistbaker.com/recipe-index/",
            "https://cookieandkate.com/recipe-index/",
        ],
        "base": "https://minimalistbaker.com/",
        "keep": lambda u: (
            (u.startswith("https://minimalistbaker.com/") or u.startswith("https://cookieandkate.com/"))
            and urllib.parse.urlparse(u).path.strip("/") != ""
            and len(urllib.parse.urlparse(u).path.strip("/").split("/")) == 1
            and not any(x in u for x in (
                "recipe-index", "category", "tag", "about", "contact", "shop",
                "privacy", "terms", "comment", "wp-", "feed", "author", "page",
                "cookbook", "newsletter", "start-here", "resources", "faq",
            ))
        ),
    },
}

_LINK = re.compile(r"\]\(([^)\s]+)\)")


def discover(family: str, limit: int, api_key: str) -> list[str]:
    src = SOURCES[family]
    seen: list[str] = []
    for list_url in src["lists"]:
        if len(seen) >= limit:
            break
        try:
            data = scrape_url(list_url, api_key)
        except Exception as e:  # noqa: BLE001 — a dead list page must not kill discovery
            print(f"  {list_url}: FAILED ({e})")
            continue
        md = (data.get("data") or {}).get("markdown", "")
        for href in _LINK.findall(md):
            url = urllib.parse.urljoin(src["base"], href)
            url = url.split("#")[0].split("?")[0] if family != "job" else url.split("#")[0]
            if src["keep"](url) and url not in seen:
                seen.append(url)
                if len(seen) >= limit:
                    break
        print(f"  {list_url}: {len(seen)} URLs so far")
    return seen[:limit]


def main() -> None:
    load_env()
    import os
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", required=True, choices=list(SOURCES))
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    key = os.environ.get("FIRECRAWL_API_KEY")
    if not key:
        raise SystemExit("FIRECRAWL_API_KEY not set")
    urls = discover(args.family, args.limit, key)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(urls) + "\n", encoding="utf-8")
    print(f"{args.family}: {len(urls)} URLs -> {out}")


if __name__ == "__main__":
    main()
