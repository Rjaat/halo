#!/usr/bin/env python3
"""Judge-runnable evaluation: scores a model (base or LoRA adapter) on the
held-out real-page eval set, using only the Halo image's transformers + this
repo's stdlib extractkit. No vLLM, no installs, no tokens.

Usage:
    python3 extraction/eval_extract.py --model Qwen/Qwen3-4B-Instruct-2507 \
        --adapter <path-or-hf-id> --data extraction/data/eval_real_v2.jsonl \
        --seeds 0 1 2 --out extraction/results.json

Prints per-seed aggregate JSON and a mean line, matching the numbers in
competition/SUBMISSION.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))

from extractkit.schemas import SCHEMAS  # noqa: E402
from extractkit.scorer import score_item  # noqa: E402

SYSTEM = (
    "You are a precise data-extraction engine. Read the page text and extract the "
    "requested fields into ONE JSON object matching the schema exactly. Use null for "
    "fields not stated in the text; never invent values. Output ONLY the JSON object."
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--data", default="extraction/data/eval_real_v2.jsonl")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1, help="generation batch (left-padded)")
    ap.add_argument("--no-thinking", action="store_true",
                    help="render the chat template with enable_thinking=False (reasoning models)")
    ap.add_argument("--reasoning-strength", default="",
                    help="Muse Glimmer reasoning level (low/medium/high); low is the trained setting")
    ap.add_argument("--limit", type=int, default=0, help="first N items (smoke tests)")
    ap.add_argument("--max-chars", type=int, default=10000, help="page-text window")
    ap.add_argument("--out", default="")
    ap.add_argument("--dump", action="store_true", help="also write raw generations beside --out")
    ap.add_argument("--system", default="", help="override the system prompt (use the one the model trained under)")
    ap.add_argument("--system-file", default="", help="read the system prompt from a file")
    args = ap.parse_args()

    from pathlib import Path

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    items = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    if args.limit:
        items = items[:args.limit]
    cfg = AutoConfig.from_pretrained(args.model)
    mt = getattr(cfg, "model_type", "")
    muse = mt == "muse_glimmer"
    gemma4 = mt == "gemma4"
    qwen4 = mt == "qwen4_moe"
    if qwen4:
        # The release root tokenizer is remote code with no template; tokenizer-compat/ is
        # transformers' own tokenizer and the template Halo trains Qwen4 with.
        tok = AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer-compat")
    else:
        tok = AutoTokenizer.from_pretrained(args.model)
    if args.batch > 1:
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
    if gemma4:
        from transformers import Gemma4ForConditionalGeneration
        model = Gemma4ForConditionalGeneration.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    elif muse:
        # Muse Glimmer is a multimodal conditional-generation class; AutoModelForCausalLM
        # does not register it. Text-only generation works with the full class.
        from transformers import MuseGlimmerForConditionalGeneration
        tok.chat_template = (Path(__file__).parent / "configs" /
                             "muse-glimmer-low-effort.jinja").read_text()
        model = MuseGlimmerForConditionalGeneration.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    elif qwen4:
        # Text tower only (the 104 GiB composite carries a vision tower this eval never uses),
        # with Halo's host-memory n-gram table: 65 GiB of weights on the card, the 38 GiB
        # table paged from the checkpoint shards in host RAM. The adapter was trained on this
        # text-only class, so it loads here rather than on the composite.
        from transformers import Qwen4MoeForCausalLM

        from halo.model_loading.finalization import finalize_loaded_model
        from halo.models.families.qwen4_exp.forwards import apply_qwen4_exp_patches

        text_cfg = cfg.get_text_config()
        apply_qwen4_exp_patches(text_cfg)
        model = Qwen4MoeForCausalLM.from_pretrained(
            args.model, config=text_cfg, torch_dtype=torch.bfloat16, device_map="cuda")
        finalize_loaded_model(model, weights_dir=args.model)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    system = (Path(args.system_file).read_text(encoding="utf-8").strip()
              if args.system_file else (args.system or SYSTEM))
    prompts = []
    for it in items:
        user = (f"Schema:\n{json.dumps(SCHEMAS[it['family']])}\n\n"
                f"Page text:\n{it['source_text'][:args.max_chars]}\n\nJSON:")
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        kw = {"enable_thinking": False} if args.no_thinking else {}
        if muse:
            level = args.reasoning_strength or "low"
            # both names: the pinned template reads reasoning_effort, the hub one reasoning_strength
            kw = {"reasoning_strength": level, "reasoning_effort": level}
        prompts.append(tok.apply_chat_template(msgs, tokenize=False,
                                               add_generation_prompt=True, **kw))

    report = {"model": args.model, "adapter": args.adapter or None,
              "data": args.data, "n": len(items), "seeds": {}}
    for seed in args.seeds:
        torch.manual_seed(seed)
        results = []
        raw = []
        for i in range(0, len(prompts), args.batch):
            chunk = prompts[i:i + args.batch]
            enc = tok(chunk, return_tensors="pt", padding=args.batch > 1,
                      truncation=True, max_length=4096).to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **enc, max_new_tokens=args.max_new_tokens,
                    do_sample=True, temperature=args.temperature, top_p=0.95,
                    pad_token_id=tok.pad_token_id or tok.eos_token_id)
            new = out[:, enc["input_ids"].shape[1]:]
            for text, it in zip(tok.batch_decode(new, skip_special_tokens=True),
                                items[i:i + args.batch]):
                results.append(score_item(text, it))
                raw.append({"id": it.get("id"), "text": text})
            done = min(i + args.batch, len(prompts))
            if done % 10 == 0 or done == len(prompts):
                print(f"seed {seed}: {done}/{len(prompts)}", flush=True)
        n = len(results)
        agg = {
            "schema_valid_rate": sum(r["valid"] for r in results) / n,
            "field_f1": sum(r["f1"] for r in results) / n,
            "fabrication_rate": sum(r["fabrication"] for r in results) / n,
        }
        report["seeds"][str(seed)] = agg
        if args.dump:
            suffix = f".seed{seed}.jsonl"
            path = (args.out[:-5] if args.out.endswith(".json") else args.out) or "eval"
            with open(path + suffix, "w", encoding="utf-8") as f:
                for row in raw:
                    f.write(json.dumps(row) + "\n")
        print(f"seed {seed}: {json.dumps(agg)}", flush=True)

    f1s = [v["field_f1"] for v in report["seeds"].values()]
    report["mean"] = {
        "field_f1": sum(f1s) / len(f1s),
        "schema_valid_rate": sum(v["schema_valid_rate"] for v in report["seeds"].values()) / len(f1s),
        "fabrication_rate": sum(v["fabrication_rate"] for v in report["seeds"].values()) / len(f1s),
    }
    print("MEAN:", json.dumps(report["mean"]), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
