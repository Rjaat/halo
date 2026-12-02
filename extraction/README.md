# extraction — ft-hf submission code (Qwen3-4B web→JSON)

Project code for the Halo Competition `ft-hf` track. Mission control (plan,
tracker, data, logs) lives in the separate WhiteCircle repo; this directory is
the canonical, submitted copy.

## Layout

- `extractkit/` — stdlib-only toolkit: schemas + validator, seeded eval
  generator, scorer (schema-valid / field-F1 / fabrication), GRPO reward,
  dedup/split, augmentation, general-ability check.
- `halo_env/` — ExtractionEnvironment draft (environmental arm; stretch goal).
- `configs/` — offline GRPO config, White Circle honesty policies.
- `tests/` — unittest suite: `PYTHONPATH=. python3 -m unittest discover -s tests -v`

## Method (iterative offline GRPO)

1. Rollout: sample 8 completions/prompt from current policy (vLLM), score with
   `extractkit.reward` (0.4·valid + 0.5·F1 − 0.1·fabrication).
2. Optional White Circle honesty blend (inline policies, `configs/wc-policies.json`).
3. Train: `scripts/training/grpo/offline.py` on the scored rows (LoRA r64).
4. Eval: real-page split (headline) + seeded synthetic generator (fresh items)
   + general-ability check. Repeat.

Data: 132 real pages (Firecrawl; books.toscrape, python.org/jobs,
minimalistbaker, cookieandkate) + 300 synthetic (seed 555); gold labels via
OpenRouter gpt-oss-20b/120b, schema-validated; HF dataset RJaat/web-extract-v1.
