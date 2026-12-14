# Halo Competition submission — ft-gemma: Gemma 4 extracts XBRL-verified financial metrics

Fifth entry from this team; the other four live on branches `work`, `ft-gpt-oss`,
`ft-nemotron` and `ft-meta`.

**Branch holding the final code:** `ft-gemma`

**Track:** `ft-gemma` · **Partner track:** Modal
**Model:** [RJaat/gemma-4-26b-a4b-financial-extract-lora](https://huggingface.co/RJaat/gemma-4-26b-a4b-financial-extract-lora)
(a LoRA adapter on `google/gemma-4-26B-A4B-it`)
**Data:** [RJaat/xbrl-earnings-extraction](https://huggingface.co/datasets/RJaat/xbrl-earnings-extraction)

## The task

Earnings-release page → `{period_end, revenue, net_income, eps_diluted, currency}` in
USD millions, for the quarter the release reports. This is the extraction step behind
earnings databases and analyst tooling — real pages, real numbers, no synthetic text.

## Why the labels are trustworthy

The gold is not model-generated. Every value comes from the filing's own **XBRL company
facts** (`RevenueFromContractWithCustomerExcludingAssessedTax` / `Revenues` /
`SalesRevenueNet`, `NetIncomeLoss`, `EarningsPerShareDiluted`) for the same period, and a row
is kept only when all three reported figures appear in the 14k-char text window the model
sees. No annotator agreement to defend; the labels are the filing's structured data.

| | |
|---|---|
| Filings | 167 8-K Item 2.02 releases, 128 companies, filed Feb–Nov 2026 |
| Train | 100 filings filed ≤ 2026-07-31 |
| Eval | **67 filings filed ≥ 2026-08-01** (temporal holdout) |
| Fields | 5 (one date, three numbers, one currency) |

## Result

| | Base | Tuned |
|---|---|---|
| field-F1, 67 fresh filings, 3 seeds | 0.887 | **0.9055** |
| schema-valid | 0.905 | **1.000** |
| fabrication (shared heuristic; ISO date not verbatim) | 0.109 | 0.0955 |

Method: Halo SFT (`scripts/training/sft.py`), attention LoRA r=64 α=128, FSDP2 ZeRO-3,
2×H100, 3 epochs, 118 s. GRPO was tried first and rejected: 98/100 rollout groups had zero
reward variance because the base already scores 0.834 — there is nothing for a group-relative
objective to learn.

## Reproduce

```bash
# train (2× H100, ~2 min)
torchrun --nproc_per_node=2 scripts/training/sft.py \
    extraction/configs/gemma-fin-sft.yaml

# evaluate base and adapter
python3 extraction/eval_extract.py --model google/gemma-4-26B-A4B-it \
    --data extraction/data/financial_eval.jsonl --seeds 0 1 2 --batch 4 --max-chars 12000
python3 extraction/eval_extract.py --model google/gemma-4-26B-A4B-it \
    --adapter RJaat/gemma-4-26b-a4b-financial-extract-lora \
    --data extraction/data/financial_eval.jsonl --seeds 0 1 2 --batch 4 --max-chars 12000
```

The data can be rebuilt from EDGAR with `extraction/tools/build_edgar_dataset.py` (public
filings, public XBRL; SEC User-Agent only, no key).

## Limitations

- English-language US GAAP releases only; no IFRS, no non-GAAP reconciliation.
- One quarter per row; the prior-year column is present and must be ignored.
- Small supervised set (100 filings) — deliberate, because the labels are authoritative.
- The base model is already strong; the measured gain is reported as-is, including any null.
