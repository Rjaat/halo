# extraction — ft-hf submission: Qwen3-4B web→JSON extraction with Halo

Post-train **Qwen/Qwen3-4B-Instruct-2507** with Halo so it reliably converts messy
web page text into schema-valid JSON (product / job / recipe families), locally.

**Track:** `ft-hf` · **Method:** iterative offline GRPO (LoRA r=64) with a
programmatic, verifiable reward.

## Reward (stdlib, in `extractkit/reward.py`)

```
r = clip(0.4 * schema_valid + 0.5 * field_F1 - 0.1 * fabrication, 0, 1)
```

- `schema_valid`: output parses as JSON and validates against the family schema.
- `field_F1`: micro-F1 over leaf values (normalized equality; numbers with
  tolerance; K-notation expanded, e.g. `$60-120K`).
- `fabrication`: fraction of non-null predicted values unsupported by the page.

## Reproduce the submitted adapter

```bash
# 1. Train (1x H100, ~65 min). Rollouts are checked in, so no GPU rollout needed.
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py \
    extraction/configs/extraction-offline-grpo.yaml

# 2. Evaluate the adapter and the base model on the held-out real-page set
python3 extraction/eval_extract.py --model Qwen/Qwen3-4B-Instruct-2507 \
    --data extraction/data/eval_real_v2.jsonl --seeds 0 1 2 --out /tmp/base.json
python3 extraction/eval_extract.py --model Qwen/Qwen3-4B-Instruct-2507 \
    --adapter extraction/checkpoints/offline-r2 \
    --data extraction/data/eval_real_v2.jsonl --seeds 0 1 2 --out /tmp/tuned.json
```

`eval_extract.py` needs only the Halo image's `transformers` (+`peft` for the
adapter) and this repo's stdlib `extractkit`; it downloads the base model from
the Hub and nothing else.

## Data

- `extraction/data/rollouts.jsonl` — 374 prompts × 8 scored completions
  (the exact offline-GRPO training input).
- `extraction/data/train_full.jsonl` — the supervised corpus the prompts come
  from (115 real pages + 350 synthetic), with provenance per row.
- `extraction/data/eval_real_v2.jsonl` — 75 held-out real pages from domains
  never used in training (WeWorkRemotely, LoveAndLemons, …) plus held-out
  books/jobs/pages, near-duplicate-clustered so no cluster spans the split.

Datasets are also on the Hub: `RJaat/web-extract-v1`.

## How the data was made

1. Firecrawl scraped 243 real pages (books.toscrape sandbox, python.org/jobs,
   WeWorkRemotely, minimalistbaker, cookieandkate, smittenkitchen, budgetbytes,
   loveandlemons), storing URL/domain/timestamp provenance.
2. `gpt-oss-20b`/`gpt-oss-120b` (OpenRouter) labelled each page as JSON; every
   label was schema-validated and every gold value verified to be supported by
   its page (the same check used at eval time).
3. Near-duplicate scan (minhash) + cluster-coherent family-stratified split.
4. Programmatic noise augmentation (boilerplate/teaser injection) with a
   fact-preservation gate.

## Files

```
extraction/
├── eval_extract.py                  # judge-runnable scorer (transformers, no vLLM)
├── extractkit/                      # schemas, generator, scorer, reward, dedup
├── configs/extraction-offline-grpo.yaml
├── configs/wc-policies.json         # White Circle honesty policies used in scoring
├── data/                            # rollouts, train, eval (checked in)
└── tests/                           # 28 unittest tests (stdlib only)
```

Run the tests: `PYTHONPATH=extraction python3 -m unittest discover -s extraction/tests`
