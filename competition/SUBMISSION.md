# Submission — ft-gpt-oss: gpt-oss-20b web→JSON extraction with Halo GRPO

**Branch holding the final code:** `ft-gpt-oss`

## Track

- Track: `ft-gpt-oss`
- Model: `unsloth/gpt-oss-20b-BF16` (gpt-oss-20b) + LoRA `RJaat/gpt-oss-20b-web-extract-lora`
- Category: — (post-training track)
- Reference row: — (post-training track)
- Best-use tracks: `modal`

## What we did

Same task, prompts and dataset as our `ft-hf` entry on Qwen3-4B (disclosed deliberately);
**different model, all-new training**. gpt-oss-20b is a strong reasoner but an unreliable
formatter: it reasons in prose before emitting JSON and only 83.6% of its answers pass the
schema. Halo offline GRPO on a verifiable reward fixes the format without touching its
general ability.

Reward: `0.4·schema_valid + 0.5·field_F1 − 0.1·fabrication`.

## Two engineering notes

1. **Hopper instead of Blackwell.** Halo's gpt-oss GRPO configs pin `flash_attention_4`
   (Blackwell only), and RL cannot fall back to SDPA because that drops the attention
   **sinks** the model needs. `flash_attention_3` makes it run on an H100. Verified with a
   20-step gate and then the full run, `ep_size=1`, single GPU.
2. **Attention-only LoRA** (`q,k,v,o`). Halo's default list also adapts
   `mlp.experts.{gate,up,down}_proj`, and vLLM refuses to load expert LoRA weights.
   Attention-only keeps the adapter loadable by vLLM and by PEFT.

## Result (3 seeds, temperature 0.7, 2048 new tokens)

| Eval set | Metric | Base | Tuned |
|---|---|---|---|
| real v2 hard (75 pages, unseen domains) | field-F1 | 0.652 | **0.704** |
| real v2 hard | schema-valid | 0.836 | **0.876** |
| real v1 (26 pages) | field-F1 | 0.592 | **0.657** |
| fresh items (seed 4242, 120 items) | field-F1 | 0.880 | **0.908** |
| general ability (40 items) | overall | 0.675 | **0.700** |

No regression in general ability; math improved 0.8 → 0.9.

## Reproduce

```bash
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py \
    extraction/configs/track2-grpo.yaml

python3 extraction/eval_extract.py --model unsloth/gpt-oss-20b-BF16 \
    --data extraction/data/eval_real_v2.jsonl --seeds 0 1 2 --max-new-tokens 2048
python3 extraction/eval_extract.py --model unsloth/gpt-oss-20b-BF16 \
    --adapter RJaat/gpt-oss-20b-web-extract-lora \
    --data extraction/data/eval_real_v2.jsonl --seeds 0 1 2 --max-new-tokens 2048
```

Rollouts are checked in (`extraction/data/rollouts_gptoss.jsonl`); no rollout server or
API key needed.

## Public artifacts

- Model: https://huggingface.co/RJaat/gpt-oss-20b-web-extract-lora
- Dataset (shared with the ft-hf entry): https://huggingface.co/datasets/RJaat/web-extract-v1
- Writeup: https://rjaat-qwen3-4b-web-extract-writeup.static.hf.space/gpt-oss.html
- Trajectories: https://huggingface.co/datasets/RJaat/halo-trajectories
- X post: https://x.com/rajeshjaat__/status/2128411963445456948
