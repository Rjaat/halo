"""Noise-variant augmentation of labeled real pages (OpenAI-compatible API).

Rewrites layout/wording while preserving facts; a variant is ACCEPTED only if
every gold leaf value is still supported by the new text (reuses the scorer's
support check, i.e. fabrication_rate(gold, variant) == 0). Provenance records
the source URL, model, and prompt version.

CLI:
    python3 -m extractkit.augment --in data/labeled/product.jsonl \
        --out data/aug/product.jsonl --base-url https://openrouter.ai/api/v1 \
        --model openai/gpt-oss-120b --key-env OPENROUTER_API_KEY --max-rows 60
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from .env import load_env
from .label import chat
from .scorer import fabrication_rate

PROMPT_VERSION = "augment-v1"
SYSTEM = (
    "You rewrite web pages for a data-extraction benchmark. Rewrite the given page "
    "with a DIFFERENT layout and wording (reorder sections, change headings, add "
    "realistic boilerplate like navigation, cookie notices, related-item teasers), "
    "but PRESERVE EVERY FACTUAL VALUE EXACTLY: names, titles, companies, prices, "
    "numbers, currencies, dates, list items. Do not add new facts about the main "
    "item, do not drop any stated field. Output only the rewritten page text."
)


def make_variant(text: str, gold: dict, base_url: str, model: str, key: str) -> str | None:
    user = f"Rewrite this page:\n\n{text[:12000]}"
    for attempt in range(2):
        try:
            out = chat(base_url, model, key, SYSTEM, user)
            if out and len(out) > 200 and fabrication_rate(gold, out) == 0.0:
                return out
        except Exception:  # noqa: BLE001 — retry once on API errors
            time.sleep(2 * (attempt + 1))
    return None


def main() -> None:
    load_env()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--max-rows", type=int, default=60)
    ap.add_argument("--sleep", type=float, default=0.5)
    args = ap.parse_args()
    key = os.environ.get(args.key_env)
    if not key:
        raise SystemExit(f"{args.key_env} not set")

    rows = [json.loads(l) for l in open(args.inp, encoding="utf-8")]
    done_urls: set[str] = set()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        for line in out_path.open(encoding="utf-8"):
            try:
                r = json.loads(line)
                u = (r.get("provenance") or {}).get("variant_of")
                if u:
                    done_urls.add(u)
            except json.JSONDecodeError:
                pass

    ok = rejected = skipped = 0
    with out_path.open("a", encoding="utf-8") as out:
        for row in rows[: args.max_rows]:
            if row.get("gold") is None:
                skipped += 1
                continue
            url = (row.get("provenance") or {}).get("url")
            if url in done_urls:
                skipped += 1
                continue
            variant = make_variant(row["source_text"], row["gold"],
                                   args.base_url, args.model, key)
            if variant is None:
                rejected += 1
                print(f"REJECTED (facts not preserved): {url}")
                continue
            new = dict(row)
            new["source_text"] = variant
            new["provenance"] = {
                **(row.get("provenance") or {}),
                "variant_of": url,
                "variant_model": args.model,
                "variant_prompt_version": PROMPT_VERSION,
                "augmented_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            out.write(json.dumps(new, ensure_ascii=False) + "\n")
            out.flush()
            ok += 1
            print(f"[{ok}] variant OK: {url}")
            time.sleep(args.sleep)
    print(f"done: {ok} variants, {rejected} rejected, {skipped} skipped -> {out_path}")


if __name__ == "__main__":
    main()
