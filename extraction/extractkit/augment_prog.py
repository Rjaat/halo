"""Programmatic noise augmentation (no API, instant, fact-preserving).

Transforms real pages: boilerplate injection, distractor teasers, bullet/heading
style changes, section separators. Original text is preserved verbatim inside
the variant, so gold support holds by construction; every variant is still
verified with fabrication_rate(gold, variant) == 0 before acceptance.

CLI:
    PYTHONPATH=src python3 -m extractkit.augment_prog --in data/labeled --out data/aug
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

from .generator import _ADJ, _BRAND, _NOUN, _fmt_money
from .schemas import CURRENCIES
from .scorer import fabrication_rate

_BOILER_TOP = [
    "Home / Shop / Deals / Cart (0)\n\nSearch the store…",
    "Skip to main content · Menu · Search",
    "We use cookies to improve your experience. Accept all cookies.",
]
_BOILER_BOTTOM = [
    "Sign up for our newsletter and get 10% off your first order.",
    "Free shipping on orders over $50. Returns within 30 days.",
    "Customer reviews (128) · Write a review · Share",
    "© 2026 The Store. All rights reserved. Privacy · Terms.",
]


def make_variant(text: str, rng: random.Random) -> str:
    parts = []
    if rng.random() < 0.8:
        parts.append(rng.choice(_BOILER_TOP))
    body = text
    style = rng.randrange(3)
    if style == 0:
        body = re.sub(r"^(\s*)- ", r"\1* ", body, flags=re.M)
    elif style == 1:
        body = re.sub(r"^## ", "### ", body, flags=re.M)
    parts.append(body)
    if rng.random() < 0.7:
        other = f"{rng.choice(_BRAND)} {rng.choice(_ADJ)} {rng.choice(_NOUN)} {rng.randrange(100, 999)}"
        parts.append(
            f"You may also like: {other} — "
            f"{_fmt_money(rng, round(rng.uniform(9, 999), 2), rng.choice(CURRENCIES))}"
        )
    if rng.random() < 0.8:
        parts.append(rng.choice(_BOILER_BOTTOM))
    return "\n\n---\n\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", default="data/labeled")
    ap.add_argument("--out", default="data/aug")
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = accepted = 0
    for p in sorted(Path(args.inp).glob("*.jsonl")):
        rows = [json.loads(l) for l in p.open(encoding="utf-8")]
        out_path = out_dir / p.name
        done_urls = set()
        if out_path.exists():
            for line in out_path.open(encoding="utf-8"):
                try:
                    r = json.loads(line)
                    u = (r.get("provenance") or {}).get("variant_of")
                    if u:
                        done_urls.add(u)
                except json.JSONDecodeError:
                    pass
        n = 0
        with out_path.open("a", encoding="utf-8") as out:
            for i, row in enumerate(rows):
                if row.get("gold") is None:
                    continue
                url = (row.get("provenance") or {}).get("url")
                if url in done_urls:
                    continue
                rng = random.Random(f"{args.seed}:{p.stem}:{i}")
                variant = make_variant(row["source_text"], rng)
                total += 1
                if fabrication_rate(row["gold"], variant) != 0.0:
                    continue  # should never happen; gate kept for safety
                new = dict(row)
                new["source_text"] = variant
                new["id"] = f"aug-{args.seed}-{p.stem}-{i:04d}"
                new["provenance"] = {
                    **(row.get("provenance") or {}),
                    "variant_of": url,
                    "variant_method": "programmatic-v1",
                    "augmented_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                out.write(json.dumps(new, ensure_ascii=False) + "\n")
                accepted += 1
                n += 1
        print(f"{p.stem}: +{n} variants")
    print(f"done: {accepted}/{total} variants accepted -> {out_dir}")


if __name__ == "__main__":
    main()
