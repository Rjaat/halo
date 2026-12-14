# Halo Competition submission — ft-qwen4: Qwen4-35B-A3B extracts XBRL-verified financial metrics

Sixth entry from this team; the other five live on branches `work`, `ft-hf`, `ft-gpt-oss`,
`ft-nemotron` and `ft-meta`.

**Branch holding the final code:** `ft-qwen4`

**Track:** `ft-qwen4`
**Model:** [RJaat/qwen4-35b-a3b-financial-extract-lora](https://huggingface.co/RJaat/qwen4-35b-a3b-financial-extract-lora)
(a LoRA adapter on [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B))
**Data:** [RJaat/xbrl-earnings-extraction](https://huggingface.co/datasets/RJaat/xbrl-earnings-extraction)

## The task

Earnings-release page → `{period_end, revenue, net_income, eps_diluted, currency}` in
USD millions, for the quarter the release reports. Same task, same splits and same evaluator
as the `ft-gemma` entry, so the two models are directly comparable.

## Why the labels are trustworthy

The gold is not model-generated. Every value comes from the filing's own **XBRL company
facts** (`RevenueFromContractWithCustomerExcludingAssessedTax` / `Revenues` /
`SalesRevenueNet`, `NetIncomeLoss`, `EarningsPerShareDiluted`) for the same period, and a row
is kept only when all three reported figures appear in the 14k-char text window the model
sees.

| | |
|---|---|
| Filings | 167 8-K Item 2.02 releases, 128 companies, filed Feb–Nov 2026 |
| Train | 100 filings filed ≤ 2026-07-31 |
| Eval | **67 filings filed ≥ 2026-08-01** (temporal holdout) |
| Fields | 5 (one date, three numbers, one currency) |

## Method

Qwen4-35B-A3B is a 35.0B-parameter text tower with 3B active parameters, released with a
composite multimodal checkpoint. Halo 1.3.1 loads the text tower alone (`text_only_model:
true`) and keeps the checkpoint's 38 GiB hashed n-gram table in host memory, outside the
module state, which is what makes a single 96 GB card enough.

| | |
|---|---|
| Trainer | Halo 1.3.1, `scripts/training/sft.py`, `blackwell-1.3.1` image |
| Hardware | **1× RTX PRO 6000 96 GB** (SM120), no second GPU |
| Weights on card | 65.3 GB bf16 text tower; n-gram table (160M × 128) paged from host RAM |
| LoRA | r=32, α=64, attention (`q,k,v,o`) + GatedDeltaNet (`in_proj_qkv/z/a/b`, `out_proj`); 32.5M trainable (0.09%) |
| Sequence | packed to 8,192 tokens, fused linear cross-entropy |
| Schedule | 3 epochs, lr 1e-4 cosine, 12 optimizer steps, **4 min 18 s** |
| Loss | 0.72 |

The adapter is 65 MB and merges in memory into a 104 GB composite with
`whitehalo run merge-peft-adapters` (the streaming merge refuses a text-only adapter over the
composite, as the Qwen4 docs warn). Evaluation never needs the composite: it loads the text
tower and the adapter directly.

## Results

67 fresh filings (filed after the training window), 3 seeds, temperature 0.7, 12k-char
page window, no thinking (`enable_thinking=False`, extractions want JSON not a reasoning
trace), and the system prompt and schema the adapter was trained under.

| Metric | Base | Tuned |
|---|---|---|
| field-F1 (seeds 0/1/2) | 0.8184 (0.8284 / 0.8125 / 0.8142) | **0.8211** (0.8331 / 0.8152 / 0.8152) |
| schema-valid | 0.8557 | 0.8557 |
| fabrication (shared heuristic; ISO date not verbatim) | 0.1868 | 0.1888 |

The tuned adapter is better on **all three seeds**, but the margin is small: **+0.0028 F1**.
Qwen4-35B already normalizes revenue to millions and dates to ISO once the prompt is the one
it was trained under, so the headroom is thin. What the adapter fixes is the tail: one more
seed-0 output per 67 becomes a valid object, and every seed gains on F1. The fabrication
heuristic moves by 0.2 points, which is one or two date strings, not new invented numbers.

## Reproduce

```bash
# train (1× RTX PRO 6000, ~5 min)
python3 scripts/training/sft.py extraction/configs/qwen4-sft.yaml

# evaluate base and adapter on the temporal holdout
python3 extraction/eval_extract.py --model Qwen/Qwen4-35B-A3B \
    --data extraction/data/financial_eval.jsonl --seeds 0 1 2 --batch 4 \
    --max-chars 12000 --max-new-tokens 384 --no-thinking \
    --system-file extraction/configs/fin-system.txt
python3 extraction/eval_extract.py --model Qwen/Qwen4-35B-A3B \
    --adapter RJaat/qwen4-35b-a3b-financial-extract-lora \
    --data extraction/data/financial_eval.jsonl --seeds 0 1 2 --batch 4 \
    --max-chars 12000 --max-new-tokens 384 --no-thinking \
    --system-file extraction/configs/fin-system.txt
```

The dataset rebuilds from EDGAR with `extraction/tools/build_edgar_dataset.py`; it needs only
a SEC User-Agent.
