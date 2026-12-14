# Halo Competition submission — ft-meta: Muse Glimmer 30B web→JSON

Fourth entry from this team; the other three live on branches `work` (ft-hf),
`ft-gpt-oss`, and `ft-nemotron`.

**Branch holding the final code:** `ft-meta`

**Track:** `ft-meta` · **Partner track:** Modal
**Model:** [RJaat/muse-glimmer-30b-web-extract-lora](https://huggingface.co/RJaat/muse-glimmer-30b-web-extract-lora)
(a LoRA adapter on `meta-models/Muse-Glimmer-30B`)
**Data:** [RJaat/web-extract-v1](https://huggingface.co/datasets/RJaat/web-extract-v1)
**Writeup:** https://rjaat-qwen3-4b-web-extract-writeup.static.hf.space/muse-glimmer.html

## Result

| | |
|---|---|
| Task | web page → schema-valid JSON (product / job / recipe) |
| Reward | `0.4·schema_valid + 0.5·field_F1 − 0.1·fabrication` |
| Held-out real pages | 75 pages from domains never trained on, 3 seeds |
| Base | field-F1 **0.786** · valid 0.942 · fabrication 0.0016 |
| Tuned | field-F1 **0.803** · valid 0.991 · fabrication 0.0016 |
| Fresh real job pages (Linkup) | **0.683 → 0.663** (52 pages, 0 training overlap; regression disclosed) |
| General ability | 0.675 → 0.675 (40 items) |

## What is in this branch

- `extraction/configs/muse-glimmer-grpo.yaml` — the exact training recipe
  (LoRA r=32 on the language model, FSDP2 **ZeRO-3**, 3 epochs, lr 2e-6).
- `extraction/configs/muse-glimmer-low-effort.jinja` — the pinned chat template whose default
  reasoning strength is **low**.
- `extraction/data/rollouts_glimmer.jsonl` — 120 prompts × 6 scored completions, the rewards
  the run trained on.
- `extraction/data/eval_real_v2.jsonl` — the held-out real-page set.
- `extraction/data/eval_fresh_jobs.jsonl` — 52 fresh job postings discovered with Linkup;
  none of their texts occur in the training corpus.
- `extraction/eval_extract.py` — judge-runnable evaluation (base or adapter), with Muse Glimmer
  loading and the low-effort template built in.

## Reproduce

```bash
# train (2× H100, ~27 min)
torchrun --nproc_per_node=2 scripts/training/grpo/offline.py \
    extraction/configs/muse-glimmer-grpo.yaml

# evaluate base and adapter on the held-out real pages
python3 extraction/eval_extract.py --model meta-models/Muse-Glimmer-30B \
    --data extraction/data/eval_real_v2.jsonl --seeds 0 1 2 --batch 4 \
    --reasoning-strength low
python3 extraction/eval_extract.py --model meta-models/Muse-Glimmer-30B \
    --adapter RJaat/muse-glimmer-30b-web-extract-lora \
    --data extraction/data/eval_real_v2.jsonl --seeds 0 1 2 --batch 4 \
    --reasoning-strength low
```

Rollouts are checked in, so training needs no rollout server and no API key.

## Method notes

1. **Reasoning effort is the switch.** At the template default `high`, the model spends the
   1024-token budget on its `to=self` reasoning and often never emits JSON (0.527 F1,
   0.70 valid on 10 pages). At `low`: 0.703 F1, 1.00 valid, 0 fabrication, shorter output.
2. **ZeRO-3, not ZeRO-2.** A 60 GB bf16 base with LoRA does not fit on 2×H100 under Halo's
   default `SHARD_GRAD_OP` at 4.2k-token sequences. `fsdp_reshard_after_forward: true`
   completes 3 epochs in 27 min.
3. **vLLM ignores a tokenizer `chat_template` assignment.** Pass
   `reasoning_strength="low"` as a template kwarg in rollouts; an assignment silently renders
   the hub template's `high` default.

## Limitations

- The base model is already strong on this task (0.786 F1); the measured GRPO gain is smaller
  than on the other tracks. The headline number is the tuned model, not a large delta.
- LoRA adapts the language-model projections only; the vision tower is untouched (text-only
  task).
- Shared dataset with our other entries; gold is model-generated (gpt-oss family) with an
  independent GLM-5.3 cross-check at ~89% leaf agreement.
- Three schema families only; no multilingual or PDF input.
