# Submission — ft-hf: Qwen3-4B web→JSON extraction with Halo GRPO

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507` (+ LoRA `RJaat/qwen3-4b-web-extract-lora`)
- Category: — (post-training track)
- Reference row: — (post-training track)
- Best-use tracks: `modal`, `firecrawl`, `openrouter`, `white-circle`, `lovable`, `baseten`

## What we did

A local 4B model that turns a messy web page into schema-valid JSON for three
families — product listings, job posts, recipes — so extraction runs privately and
free per call instead of through a hosted API.

Base Qwen3-4B-Instruct-2507 drops list items, misreads prices buried in prose and
invents values for fields the page never states. We post-train it with Halo offline
GRPO on a programmatic, verifiable reward:

```
r = clip(0.4 * schema_valid + 0.5 * field_F1 - 0.1 * fabrication, 0, 1)
```

- `schema_valid` — the first balanced JSON object parses and passes the family schema.
- `field_F1` — micro-F1 over leaf values, with money/K-notation normalisation.
- `fabrication` — fraction of non-null values with no support in the page text.

**Data**: 115 real pages scraped with Firecrawl from seven sites (marketplace sandbox,
job boards, recipe blogs), labelled by `gpt-oss-20b/120b` through OpenRouter and
verified value-by-value against each page, plus 350 synthetic rows from a seeded
generator; near-duplicate clusters are kept whole and the split is family-stratified,
so no cluster spans train and eval. The eval set contains domains the model never
trains on (WeWorkRemotely, Love & Lemons, Smitten Kitchen).

**Training**: LoRA r=64, 3 epochs, lr 2e-6, 1× H100, ~65 minutes. Rollouts are
checked in (`extraction/data/rollouts.jsonl`), so the run needs no rollout server.

## Result

| Eval set | Base F1 | Tuned F1 |
|---|---|---|
| real v1 (26 pages) | 0.639 | **0.838** |
| **real v2 hard (75 pages, unseen domains)** | **0.625** | **0.778** |
| synthetic generator (120 items) | 0.911 | **0.991** |
| general-ability check (40 items) | 0.925 | 0.925 |

Schema-validity on the hard set rises 0.991 → **1.000**; fabrication stays ≤1%;
general ability is unchanged. Three seeds (0,1,2), temperature 0.7.

## How reliable is the gold?

Two independent annotators from different model families (OpenRouter `gpt-oss`, Baseten
`GLM-5.3-Flash`) agree on **87.3% of leaf values** across 90 pages — 93.6% on product,
85.6% on job, 76.7% on recipe. Disagreement concentrates in free-text lists, which bounds
the real-page score; the fresh-item eval uses programmatic gold and is unaffected.

## Reproduce

```bash
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py \
    extraction/configs/extraction-offline-grpo.yaml

python3 extraction/eval_extract.py --model Qwen/Qwen3-4B-Instruct-2507 \
    --data extraction/data/eval_real_v2.jsonl --seeds 0 1 2
```

`eval_extract.py` uses only `transformers` (+`peft`) from the public Halo image and
the repo's stdlib toolkit — no installs, no tokens.

## Public artifacts

- Model: https://huggingface.co/RJaat/qwen3-4b-web-extract-lora
- Dataset: https://huggingface.co/datasets/RJaat/web-extract-v1
- Writeup: https://rjaat-qwen3-4b-web-extract-writeup.static.hf.space/
- Trajectories: https://huggingface.co/datasets/RJaat/halo-trajectories
- Showcase (Lovable): https://blue-ribbon-research.lovable.app
- Live demo (URL → JSON, L4): https://rajgadhwal99--halo-extract-demo-web.us-east.modal.run/
- X post: https://x.com/rajeshjaat__/status/2128086016754131201

**Branch holding the final code:** `work`
