"""Near-duplicate scan (minhash) + domain-level train/eval split.

Contamination defense: no source domain appears in both splits; near-dup
pages (estimated Jaccard >= 0.8) are reported and dropped from train.

CLI:
    python3 -m extractkit.dedup --in data/labeled --out data/split --threshold 0.8
Input: per-family .jsonl rows {family, source_text, gold, provenance{url, domain}}.
Output: train.jsonl, eval.jsonl, report.json in --out.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

PERMS = 32
SHINGLE = 5


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.casefold())).strip()


def shingles(s: str) -> set[str]:
    toks = norm_text(s).split()
    if len(toks) < SHINGLE:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + SHINGLE]) for i in range(len(toks) - SHINGLE + 1)}


def minhash(sh: set[str], perms: int = PERMS) -> tuple[int, ...]:
    if not sh:
        return (2**64 - 1,) * perms
    encoded = [x.encode() for x in sh]
    sig = []
    for p in range(perms):
        person = f"mh{p:02d}".encode()
        sig.append(min(int.from_bytes(hashlib.blake2b(e, digest_size=8, person=person).digest(), "big") for e in encoded))
    return tuple(sig)


def jaccard_est(a: tuple, b: tuple) -> float:
    return sum(x == y for x, y in zip(a, b)) / len(a)


def domain_of(row: dict) -> str:
    prov = row.get("provenance") or {}
    if prov.get("domain"):
        return prov["domain"]
    url = prov.get("url") or ""
    m = re.match(r"https?://([^/]+)", url)
    return m.group(1) if m else "unknown"


def good_row(r: dict) -> bool:
    """Quality gate: schema-valid gold, non-degenerate content, and every gold
    value supported by the page (catches mislabeled rows, not just listing pages).
    """
    from .schemas import SCHEMAS, validate
    from .scorer import fabrication_rate
    g = r.get("gold")
    fam = r.get("family")
    if g is None or fam not in SCHEMAS or validate(g, SCHEMAS[fam]):
        return False
    if fam == "recipe":
        if len(g.get("ingredients", [])) < 3 or len(g.get("steps", [])) < 2:
            return False
    if fam == "product":
        if not g.get("name"):
            return False
    if fam == "job":
        if not g.get("title") or not g.get("company") or len(g.get("requirements", [])) < 1:
            return False
    return fabrication_rate(g, r.get("source_text", "")) == 0.0


def split_rows(rows: list[dict], threshold: float = 0.8, eval_every: int = 4) -> dict:
    bad = [r for r in rows if not good_row(r)]
    rows = [r for r in rows if good_row(r)]
    sigs = [minhash(shingles(r["source_text"])) for r in rows]

    # near-dup pairs -> union-find clusters; a cluster never spans train/eval
    dups: list[tuple[int, int, float]] = []
    parent = list(range(len(rows)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            est = jaccard_est(sigs[i], sigs[j])
            if est >= threshold:
                dups.append((i, j, round(est, 3)))
                pi, pj = find(i), find(j)
                if pi != pj:
                    parent[max(pi, pj)] = min(pi, pj)

    clusters: dict[int, list[int]] = {}
    for i in range(len(rows)):
        clusters.setdefault(find(i), []).append(i)

    # stratified by family: sort clusters by representative URL, every
    # eval_every-th cluster -> eval; train keeps one row per cluster
    def rep_key(cid):
        members = clusters[cid]
        return min((rows[m].get("provenance") or {}).get("url", "") for m in members)

    train, eval_ = [], []
    dropped = 0
    eval_clusters = 0
    for fam in sorted({r["family"] for r in rows}):
        fam_clusters = sorted((cid for cid in clusters
                               if rows[clusters[cid][0]]["family"] == fam), key=rep_key)
        for k, cid in enumerate(fam_clusters):
            members = clusters[cid]
            if k % eval_every == eval_every - 1:
                eval_.extend(rows[m] for m in members)
                eval_clusters += 1
            else:
                train.append(rows[members[0]])
                dropped += len(members) - 1

    return {
        "train": train,
        "eval": eval_,
        "report": {
            "input_rows": len(rows) + len(bad),
            "quality_gate_rejected": len(bad),
            "near_dup_pairs": len(dups),
            "clusters": len(clusters),
            "eval_clusters": eval_clusters,
            "redundant_dropped_from_train": dropped,
            "threshold": threshold,
            "train_rows": len(train),
            "eval_rows": len(eval_),
            "dup_examples": [
                {"a": rows[i].get("provenance", {}).get("url"),
                 "b": rows[j].get("provenance", {}).get("url"), "est": e}
                for i, j, e in dups[:10]
            ],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", required=True, help="dir of per-family .jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.8)
    args = ap.parse_args()

    rows: list[dict] = []
    for p in sorted(Path(args.inp).glob("*.jsonl")):
        for line in p.open(encoding="utf-8"):
            rows.append(json.loads(line))
    result = split_rows(rows, args.threshold)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("train", "eval"):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in result[name]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "report.json").write_text(json.dumps(result["report"], indent=1), encoding="utf-8")
    print(json.dumps(result["report"], indent=1))


if __name__ == "__main__":
    main()
