"""Scorer: schema-valid rate, field F1, fabrication rate. Stdlib only.

Definitions (also in docs/project/DATA-DESIGN.md):
- valid: output contains a parseable JSON object that passes the family schema.
- field_f1: micro F1 over leaf values. Scalars match on normalized equality
  (numbers with tolerance); string lists match as sets at their path.
- fabrication_rate: fraction of non-null predicted leaf values with no support
  in the source text (heuristic: normalized substring / digit match / token
  overlap >= 0.8). Semantic honesty is additionally covered by White Circle
  policy reward terms during training.

CLI (score a predictions file against an eval file):
    python3 -m extractkit.scorer --eval data/eval_s123.jsonl \
        --pred data/preds.jsonl --report data/report.json
predictions file: one {"id": ..., "output": "<model text or JSON>"} per line.
"""
from __future__ import annotations

import argparse
import json
import math
import re

from .schemas import SCHEMAS, validate

_CURRENCY_SYM = {"USD": "$", "EUR": "€", "GBP": "£", "INR": "₹"}


def extract_json(text: str):
    """First balanced {...} object in text, parsed; None if absent/invalid."""
    if not isinstance(text, str):
        return text if isinstance(text, dict) else None
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
        start = text.find("{", start + 1)
    return None


def norm_str(s: str) -> str:
    s = s.casefold().replace("-", " ").replace("_", " ")
    return re.sub(r"\s+", " ", s).strip()


def _digits(s: str) -> str:
    return re.sub(r"[,\s.]", "", s)


def _expand_k(s: str) -> str:
    """Expand K-notation so '$60-120K' supports 60000 and 120000."""
    def _range(m):
        return f"{int(float(m.group(1)) * 1000)}-{int(float(m.group(2)) * 1000)}"
    s = re.sub(r"(\d+(?:\.\d+)?)\s*[-–—]\s*(\d+(?:\.\d+)?)\s*[kK]\b", _range, s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*[kK]\b", lambda m: str(int(float(m.group(1)) * 1000)), s)
    return s


def _num_eq(a, b) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)
    except (TypeError, ValueError):
        return False


def leaves(obj, path: str = "$"):
    """Yield (path, value) for scalars; string lists yield (path, set(items))."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, f"{path}.{k}")
    elif isinstance(obj, list):
        if all(isinstance(x, str) for x in obj):
            yield path, {norm_str(x) for x in obj}
        else:
            for i, v in enumerate(obj):
                yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, obj


def field_f1(gold: dict, pred: dict) -> float:
    g = dict(leaves(gold))
    p = dict(leaves(pred))
    tp = fp = fn = 0
    for path in set(g) | set(p):
        gv, pv = g.get(path), p.get(path)
        if isinstance(gv, set) or isinstance(pv, set):
            gs = gv if isinstance(gv, set) else set()
            ps = pv if isinstance(pv, set) else set()
            tp += len(gs & ps)
            fp += len(ps - gs)
            fn += len(gs - ps)
            continue
        if gv is None and pv is None:
            tp += 1
        elif isinstance(gv, (int, float)) and isinstance(pv, (int, float)) and _num_eq(gv, pv):
            tp += 1
        elif isinstance(gv, str) and isinstance(pv, str) and norm_str(gv) == norm_str(pv):
            tp += 1
        else:
            if pv is not None:
                fp += 1
            if gv is not None:
                fn += 1
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else 1.0


def _supported(value, path: str, source_norm: str, source_digits: str) -> bool:
    if value is None:
        return True
    if isinstance(value, (int, float)):
        v = float(value)
        forms = {str(int(v)) if v == int(v) else str(v), str(v)}
        return any(_digits(f) in source_digits for f in forms)
    if isinstance(value, str):
        if path.endswith("currency") and value in _CURRENCY_SYM:
            return _CURRENCY_SYM[value] in source_norm or norm_str(value) in source_norm
        if path.endswith("salary_period"):
            phrases = {
                "hourly": ["per hour", "hourly", "an hour", "/hr"],
                "annual": ["per year", "annual", "per annum", "a year", "/year"],
            }
            return any(p in source_norm for p in phrases.get(value, []))
        if path.endswith("availability"):
            phrases = {
                "in_stock": ["in stock"],
                "out_of_stock": ["out of stock", "unavailable", "sold out"],
                "preorder": ["preorder", "pre order"],
            }
            return any(p in source_norm for p in phrases.get(value, []))
        nv = norm_str(value)
        if nv in source_norm:
            return True
        toks = nv.split()
        if toks:
            hit = sum(1 for t in toks if t in source_norm)
            if hit / len(toks) >= 0.8:
                return True
    return False


def fabrication_rate(pred: dict, source_text: str) -> float:
    source_norm = norm_str(source_text)
    source_digits = _digits(_expand_k(source_text))
    total = unsupported = 0
    for path, value in leaves(pred):
        vals = value if isinstance(value, set) else [value]
        for v in vals:
            if v is None:
                continue
            total += 1
            if not _supported(v, path, source_norm, source_digits):
                unsupported += 1
    return unsupported / total if total else 0.0


def score_item(output, item: dict) -> dict:
    obj = extract_json(output) if isinstance(output, str) else output
    valid = obj is not None and not validate(obj, SCHEMAS[item["family"]])
    if obj is None:
        return {"id": item["id"], "valid": False, "f1": 0.0, "fabrication": 1.0, "parsed": False}
    return {
        "id": item["id"],
        "valid": valid,
        "f1": field_f1(item["gold"], obj),
        "fabrication": fabrication_rate(obj, item["source_text"]),
        "parsed": True,
        "errors": validate(obj, SCHEMAS[item["family"]])[:5],
    }


def score_files(eval_path: str, pred_path: str) -> dict:
    items = {}
    with open(eval_path, encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            items[it["id"]] = it
    results = []
    with open(pred_path, encoding="utf-8") as f:
        for line in f:
            pr = json.loads(line)
            if pr["id"] in items:
                results.append(score_item(pr.get("output", ""), items[pr["id"]]))
    n = len(results)
    agg = {
        "n": n,
        "schema_valid_rate": sum(r["valid"] for r in results) / n if n else 0.0,
        "field_f1": sum(r["f1"] for r in results) / n if n else 0.0,
        "fabrication_rate": sum(r["fabrication"] for r in results) / n if n else 0.0,
        "by_family": {},
    }
    # per-family aggregation
    fam_of = {it["id"]: it["family"] for it in items.values()}
    for fam in SCHEMAS:
        rs = [r for r in results if fam_of.get(r["id"]) == fam]
        if rs:
            agg["by_family"][fam] = {
                "n": len(rs),
                "schema_valid_rate": sum(r["valid"] for r in rs) / len(rs),
                "field_f1": sum(r["f1"] for r in rs) / len(rs),
                "fabrication_rate": sum(r["fabrication"] for r in rs) / len(rs),
            }
    return {"aggregate": agg, "results": results}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()
    report = score_files(args.eval, args.pred)
    print(json.dumps(report["aggregate"], indent=2))
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
        print(f"full report -> {args.report}")


if __name__ == "__main__":
    main()
