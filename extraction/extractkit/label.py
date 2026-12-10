"""Gold-label generator via any OpenAI-compatible chat API (stdlib only).

Works with Nebius Token Factory, OpenRouter, OpenAI, Mistral — pass --base-url
and --model; the API key is read from --key-env (default NEBIUS_API_KEY).
Validates every label against the family schema, retries up to 2 times, and
stores full provenance (model, prompt version, base URL) for the data review.

CLI:
    python3 -m extractkit.label --in data/raw --out data/labeled.jsonl \
        --family product --base-url https://api.tokenfactory.nebius.com/v1 \
        --model <open-model-id> --key-env NEBIUS_API_KEY --max-rows 1000
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

from .schemas import SCHEMAS, validate
from .scorer import extract_json

PROMPT_VERSION = "gold-v2"
SYSTEM = (
    "You are a precise data-extraction engine. Extract the requested fields from "
    "the page text into ONE JSON object matching the schema exactly. Rules: use "
    "null for fields not stated in the text; never invent values; numbers as "
    "numbers (no currency symbols); currency as ISO code (USD/EUR/GBP/INR); "
    "salary_period as hourly or annual exactly as the page states (null if "
    "unclear); availability as in_stock/out_of_stock/preorder; employment_type as "
    "full_time/part_time/contract/internship. Output ONLY the JSON object."
)


def chat(base_url: str, model: str, key: str, system: str, user: str, timeout: int = 120) -> str:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions", data=body, method="POST",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode())
    return data["choices"][0]["message"]["content"]


def label_page(text: str, family: str, base_url: str, model: str, key: str) -> tuple[dict | None, list]:
    schema = json.dumps(SCHEMAS[family], indent=1)
    user = f"Schema:\n{schema}\n\nPage text:\n{text[:12000]}\n\nJSON:"
    errors: list = []
    for attempt in range(3):
        try:
            out = chat(base_url, model, key, SYSTEM, user)
            obj = extract_json(out)
            if obj is None:
                errors.append(f"attempt {attempt}: no JSON")
                continue
            errs = validate(obj, SCHEMAS[family])
            if not errs:
                return obj, errors
            errors.append(f"attempt {attempt}: {errs[:3]}")
            user = f"Schema:\n{schema}\n\nPage text:\n{text[:12000]}\n\nYour last answer had errors: {errs[:5]}. Output corrected JSON only:"
        except Exception as e:  # noqa: BLE001 — network/API errors are retried
            errors.append(f"attempt {attempt}: {e}")
            time.sleep(2 * (attempt + 1))
    return None, errors


def main() -> None:
    from .env import load_env
    load_env()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", required=True, help="dir of scrape JSON files or a .jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--family", required=True, choices=list(SCHEMAS))
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--key-env", default="NEBIUS_API_KEY")
    ap.add_argument("--max-rows", type=int, default=1000)
    ap.add_argument("--sleep", type=float, default=0.5)
    args = ap.parse_args()

    key = os.environ.get(args.key_env)
    if not key:
        raise SystemExit(f"{args.key_env} not set")

    src = Path(args.inp)
    pages: list[dict] = []
    if src.is_dir():
        for p in sorted(src.glob("*.json")):
            pages.append(json.loads(p.read_text(encoding="utf-8")))
    else:
        pages = [json.loads(l) for l in src.open(encoding="utf-8")]

    done = skipped = 0
    # cache: skip pages already labeled in a previous run (by source URL)
    labeled_urls: set[str] = set()
    out_path = Path(args.out)
    if out_path.exists():
        for line in out_path.open(encoding="utf-8"):
            try:
                row = json.loads(line)
                u = (row.get("provenance") or {}).get("url")
                if u and row.get("gold") is not None:
                    labeled_urls.add(u)
            except json.JSONDecodeError:
                pass
    with open(args.out, "a", encoding="utf-8") as out:
        for page in pages[: args.max_rows]:
            if page.get("url") in labeled_urls:
                skipped += 1
                continue
            text = page.get("markdown") or page.get("source_text") or ""
            if len(text) < 200:
                skipped += 1
                continue
            gold, errors = label_page(text, args.family, args.base_url, args.model, key)
            row = {
                "family": args.family,
                "source_text": text,
                "gold": gold,
                "provenance": {
                    "url": page.get("url"), "domain": page.get("domain"),
                    "model": args.model, "base_url": args.base_url,
                    "prompt_version": PROMPT_VERSION,
                    "labeled_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "errors": errors,
                },
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            done += 1
            if gold is None:
                skipped += 1
            print(f"[{done}] {'OK' if gold else 'FAILED'} {page.get('url', '?')}")
            time.sleep(args.sleep)
    print(f"done: {done} rows attempted, {skipped} skipped/failed -> {args.out}")


if __name__ == "__main__":
    main()
