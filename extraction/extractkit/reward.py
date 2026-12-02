"""Programmatic GRPO reward terms for structured extraction.

r = clip( w_schema * valid + w_fields * field_f1 - w_honesty * fabrication , 0, 1 )

The White Circle policy term (semantic honesty / reward-hacking control) is
configured separately in the Halo GRPO config as a `whitecircle` reward term;
this module is the verifiable, stdlib-only part. Weights are frozen in the
training recipe and recorded in the manifest.
"""
from __future__ import annotations

from .scorer import score_item

DEFAULT_WEIGHTS = {"schema": 0.4, "fields": 0.5, "honesty": 0.1}


def reward(completion: str, item: dict, weights: dict | None = None) -> dict:
    """Return {'reward': float in [0,1], breakdown...} for one completion."""
    w = weights or DEFAULT_WEIGHTS
    s = score_item(completion, item)
    raw = w["schema"] * float(s["valid"]) + w["fields"] * s["f1"] - w["honesty"] * s["fabrication"]
    r = max(0.0, min(1.0, raw))
    return {"reward": r, **s}
