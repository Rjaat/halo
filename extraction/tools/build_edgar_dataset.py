"""Build a financial-metrics extraction set from SEC 8-K earnings releases + XBRL gold.

Input : an 8-K Exhibit 99.1 earnings press release (real page text).
Gold  : the same period's XBRL company facts (Revenue, NetIncomeLoss,
        EarningsPerShareDiluted) — authoritative, no LLM labels.
Split : train on filings filed <= 2026-07-31, eval on >= 2026-08-01 (temporal).

Usage:
  python3 scripts/build_edgar_dataset.py --limit 6 --out data/financial_probe.jsonl
  python3 scripts/build_edgar_dataset.py --out data/financial.jsonl

Requires no key. SEC asks for a descriptive User-Agent and <=10 req/s.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import time
import urllib.request
from pathlib import Path

UA = "WhiteCircle-Research research@whitecircle.example"
CACHE = Path("/tmp/edgar_cache")
CACHE.mkdir(parents=True, exist_ok=True)

TICKERS = [
    # tech / comms
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "ORCL", "CRM",
    "ADBE", "AMD", "INTC", "QCOM", "TXN", "MU", "AMAT", "LRCX", "KLAC", "NOW",
    "INTU", "IBM", "CSCO", "ACN", "SHOP", "NFLX", "DIS", "CMCSA", "T", "VZ",
    "TMUS", "UBER", "ABNB", "PYPL", "COIN", "V", "MA",
    # retail / consumer
    "WMT", "COST", "TGT", "HD", "LOW", "NKE", "SBUX", "MCD", "KO", "PEP",
    "PG", "CL", "KMB", "GIS", "K", "HSY", "MDLZ", "MO", "PM", "EL",
    "LULU", "TJX", "ROST", "DG", "DLTR", "BKNG", "MAR", "HLT", "DASH",
    # health
    "UNH", "CVS", "CI", "ELV", "HUM", "MCK", "JNJ", "PFE", "MRK", "ABBV",
    "LLY", "BMY", "AMGN", "GILD", "REGN", "VRTX", "MRNA", "TMO", "DHR", "ABT",
    "SYK", "MDT", "BSX", "ISRG",
    # industrial / transport / energy / materials
    "GE", "HON", "MMM", "CAT", "DE", "BA", "LMT", "RTX", "NOC", "GD",
    "EMR", "ETN", "PH", "ITW", "CSX", "UNP", "NSC", "FDX", "UPS", "DAL",
    "UAL", "LUV", "XOM", "CVX", "COP", "SLB", "OXY", "PSX", "MPC", "VLO",
    "FCX", "NEM", "LIN", "APD", "SHW", "ECL", "DOW", "DD", "PPG",
]

REVENUE_TAGS = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
]


def fetch(url: str) -> bytes:
    key = CACHE / (re.sub(r"[^A-Za-z0-9._-]", "_", url)[-180:])
    if key.exists():
        return key.read_bytes()
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as f:
        data = f.read()
    key.write_bytes(data)
    time.sleep(0.12)
    return data


def jget(url: str) -> dict:
    try:
        return json.loads(fetch(url))
    except Exception:
        return {}


def strip_html(h: str) -> str:
    t = re.sub(r"<(script|style).*?</\1>", "", h, flags=re.S | re.I)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(t)
    t = t.replace("\xa0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t)
    return t.strip()


def company_tickers() -> dict[str, str]:
    d = jget("https://www.sec.gov/files/company_tickers.json")
    return {v["ticker"]: str(v["cik_str"]).zfill(10) for v in d.values()}


def filing_list(cik: str) -> list[dict]:
    d = jget(f"https://data.sec.gov/submissions/CIK{cik}.json")
    r = (d.get("filings") or {}).get("recent") or {}
    out = []
    for form, date, acc, doc, items in zip(r.get("form", []), r.get("filingDate", []),
                                           r.get("accessionNumber", []), r.get("primaryDocument", []),
                                           r.get("items", [])):
        if form == "8-K" and "2.02" in (items or "") and "2026-02-01" <= date <= "2026-11-30":
            out.append({"date": date, "acc": acc, "doc": doc})
    return out


def exhibit_text(cik: str, acc: str, primary: str) -> tuple[str, str]:
    idx = jget(f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/index.json")
    items = (idx.get("directory") or {}).get("item") or []
    cands = []
    for it in items:
        n = it["name"]
        if n.endswith(".htm") and n != primary:
            try:
                size = int(it.get("size") or 0)
            except ValueError:
                size = 0
            cands.append((size, n))
    cands.sort(reverse=True)
    for _, name in cands[:4]:
        raw = fetch(f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{name}")
        text = strip_html(raw.decode("utf-8", errors="ignore"))
        low = text.lower()
        if len(text) >= 3000 and ("revenue" in low or "net sales" in low) and \
                ("net income" in low or "net loss" in low or "earnings per share" in low):
            return text, name
    return "", ""


def concept(cik: str, tag: str) -> list[dict]:
    d = jget(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik}/us-gaap/{tag}.json")
    return (d.get("units") or {}).get("USD", []) or (d.get("units") or {}).get("USD/shares", [])


def pick_quarter(facts: list[dict], filing_date: str, with_duration: bool):
    """Latest quarterly fact ending near the filing date."""
    best = None
    for f in facts:
        end = f.get("end") or ""
        if end < "2026-01-01" or end > "2026-12-31":
            continue
        if with_duration:
            start = f.get("start") or ""
            if not start:
                continue
            days = (time.mktime(time.strptime(end, "%Y-%m-%d")) -
                    time.mktime(time.strptime(start, "%Y-%m-%d"))) / 86400
            if not 70 <= days <= 110:
                continue
        if f.get("fp") not in ("Q1", "Q2", "Q3", "Q4"):
            continue
        # filing must be near the period end
        d0 = time.mktime(time.strptime(filing_date, "%Y-%m-%d"))
        d1 = time.mktime(time.strptime(end, "%Y-%m-%d"))
        if not (-5 <= (d0 - d1) / 86400 <= 100):
            continue
        if best is None or end > best["end"]:
            best = f
    return best


def fmt(v: float, scale: float) -> str:
    x = v / scale
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:,.2f}"


def detect_scale(value_abs: float, text: str) -> str | None:
    """Return million/thousand/billion if the reported figure appears in the text."""
    for unit, scale in (("million", 1e6), ("thousand", 1e3), ("billion", 1e9)):
        s = fmt(value_abs, scale)
        if s in text or s.replace(",", "") in text.replace(",", "").replace(" ", ""):
            return unit
    return None


def build_row(ticker: str, cik: str, f: dict) -> dict | None:
    text, exhibit = exhibit_text(cik, f["acc"], f["doc"])
    if not text:
        return None
    # revenue
    rev = ni = eps = None
    rev_tag = ""
    for tag in REVENUE_TAGS:
        facts = concept(cik, tag)
        q = pick_quarter(facts, f["date"], with_duration=True)
        if q:
            rev, rev_tag = float(q["val"]), tag
            break
    qn = pick_quarter(concept(cik, "NetIncomeLoss"), f["date"], with_duration=True)
    if qn:
        ni = float(qn["val"])
    if rev is not None and ni is not None:
        end = ""
        # align EPS and net income to the revenue period
        facts = concept(cik, "EarningsPerShareDiluted")
        for x in facts:
            if x.get("end") == q.get("end") and x.get("fp") in ("Q1", "Q2", "Q3", "Q4"):
                eps = float(x["val"])
        end = q.get("end", "")
        window = text[:14000]
        unit = detect_scale(rev, window)
        unit_ni = detect_scale(ni, window)
        eps_s = f"{eps:.2f}" if eps is not None else ""
        if unit and unit_ni and eps_s and (eps_s in window or eps_s.lstrip("0") in window):
            gold = {
                "period_end": end,
                "revenue": round(rev / 1e6, 3),
                "net_income": round(ni / 1e6, 3),
                "eps_diluted": eps, "currency": "USD",
            }
            return {
                "id": f"{ticker}-{f['date']}",
                "family": "financial",
                "source_text": text[:14000],
                "gold": gold,
                "provenance": {"ticker": ticker, "cik": cik, "url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{f['acc'].replace('-', '')}/{exhibit}",
                               "filing_date": f["date"], "accession": f["acc"], "exhibit": exhibit,
                               "revenue_tag": rev_tag, "period_end": end},
            }
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tick = company_tickers()
    todo = [t for t in TICKERS if t in tick][: args.limit or None]
    rows = []
    for i, t in enumerate(todo, 1):
        cik = tick[t]
        try:
            filings = filing_list(cik)
        except Exception as e:
            print(f"[{i}] {t}: submissions failed ({e})")
            continue
        for f in filings:
            if any(r["provenance"]["ticker"] == t and r["provenance"]["filing_date"] == f["date"] for r in rows):
                continue
            try:
                row = build_row(t, cik, f)
            except Exception as e:
                print(f"  {t} {f['date']}: {e}")
                row = None
            if row:
                rows.append(row)
                print(f"[{i}] {t} {f['date']}: OK rev={row['gold']['revenue']}M ni={row['gold']['net_income']}M eps={row['gold']['eps_diluted']}")
            else:
                print(f"[{i}] {t} {f['date']}: no aligned gold")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
