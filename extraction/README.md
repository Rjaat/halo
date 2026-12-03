# `extraction/` — web→JSON extraction with Halo

Post-train a small model with **Halo** so it turns messy web page text into
**schema-valid JSON** for three families: `product`, `job`, `recipe` — running locally,
no per-call API.

This directory holds the toolkit and the artifacts for the entry in **this branch**.
The manifest and the one-page description are in `competition/`:

| Branch | Entry | Model | Config |
|---|---|---|---|
| `work` | `ft-hf` | Qwen3-4B-Instruct-2507 | `configs/extraction-offline-grpo.yaml` |
| `ft-gpt-oss` | `ft-gpt-oss` | gpt-oss-20b (BF16) | `configs/track2-grpo.yaml` |

`competition/submission.yaml` in the branch you are reading is authoritative for which
entry this is.

## Reward (stdlib, `extractkit/reward.py`)

```
r = clip(0.4 * schema_valid + 0.5 * field_F1 - 0.1 * fabrication, 0, 1)
```

- `schema_valid` — the first balanced JSON object parses and validates against the
  family schema.
- `field_F1` — micro-F1 over leaf values; money and K-notation normalised
  (`$1,299.00`, `1.299,00 €`, `$60-120K` → 60000/120000), enums matched by phrase
  (`In stock` → `in_stock`, `per hour` → `hourly`).
- `fabrication` — share of non-null predicted values with no support in the page.

## Layout

```
extraction/
├── eval_extract.py              # judge-runnable scorer: transformers + PEFT, no vLLM
├── extractkit/                  # schemas, generator, scorer, reward, dedup, augment
├── configs/                     # offline-GRPO config for this entry + WC policies
├── data/                        # rollouts, train, eval (checked in)
└── tests/                       # 28 unittest tests, stdlib only
```

## Train

```bash
# ft-hf (Qwen3-4B)
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py \
    extraction/configs/extraction-offline-grpo.yaml

# ft-gpt-oss (gpt-oss-20b, Hopper: flash_attention_3)
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py \
    extraction/configs/track2-grpo.yaml
```

Rollouts are checked in (`data/rollouts.jsonl`, `data/rollouts_gptoss.jsonl`), so no
rollout server and no API key are needed.

## Evaluate

```bash
# base
python3 extraction/eval_extract.py --model <base model> \
    --data extraction/data/eval_real_v2.jsonl --seeds 0 1 2

# tuned
python3 extraction/eval_extract.py --model <base model> \
    --adapter <adapter repo> --data extraction/data/eval_real_v2.jsonl --seeds 0 1 2
```

`eval_extract.py` needs only `transformers` (+`peft`) from the public Halo image and this
directory's stdlib toolkit.

## Tests

```bash
PYTHONPATH=extraction python3 -m unittest discover -s extraction/tests
```

Both entries share the task, dataset and evaluation harness; the models and all training
runs are separate. Data construction (Firecrawl scraping, OpenRouter labelling, White
Circle honesty scoring, the annotator-agreement study) is documented once, in the
`ft-hf` writeup.
