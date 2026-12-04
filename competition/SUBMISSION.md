# Submission — ft-nemotron: Nemotron 3.5 Lightning web→JSON with Halo GRPO

**Branch holding the final code:** `ft-nemotron`

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` + LoRA `RJaat/nemotron-3.5-lightning-web-extract-lora`
- Category: — (post-training track)
- Reference row: — (post-training track)
- Best-use tracks: `modal`

## What we did

Third entry from this team: same task, prompts and dataset as `ft-hf` and `ft-gpt-oss`
(disclosed), with a new model and all-new training. Nemotron 3.5 Lightning is strong on clean
synthetic pages (0.970 F1) but weaker on real unseen-domain pages (0.654); Halo offline GRPO
closes part of that gap while keeping the model local.

## Two findings that decided the track

1. **Thinking off.** With `enable_thinking: true` the model spends the budget on a reasoning
   trace and never emits JSON — reward **0.013**. Rendered with `enable_thinking: false`:
   reward **0.78**. The template is shipped in `extraction/configs/nemotron-nothink.jinja`.
2. **Attention-only LoRA.** Halo's default targets also adapt MoE experts and save a
   `LORA_WITH_EP_EXPERT_LORA` adapter that **stock PEFT cannot load**. `q,k,v,o` only gives a
   standard 15 MB `LORA` adapter that PEFT and vLLM both load.

## Result (75 held-out real pages, 3 seeds)

| Metric | Base | Tuned |
|---|---|---|
| field-F1 | 0.654 | **0.695** |
| schema-valid | 0.751 | 0.707 |
| fabrication | 0.024 | 0.030 |
| fresh items (seed 4242, 1 seed) | 0.970 | **0.984** |

Every tuned seed beats every base seed on F1 (0.692/0.685/0.708 vs 0.643/0.664/0.653).
The schema-validity dip is real and reported.

## Reproduce

```bash
torchrun --nproc_per_node=2 scripts/training/grpo/offline.py \
    extraction/configs/nemotron-grpo.yaml

python3 extraction/eval_extract.py --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
    --data extraction/data/eval_real_v2.jsonl --seeds 0 1 2 --no-thinking --batch 4
python3 extraction/eval_extract.py --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
    --adapter RJaat/nemotron-3.5-lightning-web-extract-lora \
    --data extraction/data/eval_real_v2.jsonl --seeds 0 1 2 --no-thinking --batch 4
```

Rollouts are checked in (`extraction/data/rollouts_nemotron.jsonl`).

## Public artifacts

- Model: https://huggingface.co/RJaat/nemotron-3.5-lightning-web-extract-lora
- Dataset (shared): https://huggingface.co/datasets/RJaat/web-extract-v1
- Writeup: https://rjaat-qwen3-4b-web-extract-writeup.static.hf.space/nemotron.html
- Trajectories: https://huggingface.co/datasets/RJaat/halo-trajectories
- X post: https://x.com/rajeshjaat__/status/2128769161153368460
