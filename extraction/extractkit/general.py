"""General-ability check: 40 items, 4 categories, programmatic scoring.

Early-warning mirror of the judges' fixed general check (instruction following,
general knowledge, math, tool use). Compare base vs tuned; a clear drop costs
points, a large drop disqualifies. Our thresholds: warn >5pp, alarm >15pp.

CLI (score a predictions file):
    python3 -m extractkit.general --pred preds.jsonl
"""
from __future__ import annotations

import argparse
import json
import re

from .scorer import extract_json, norm_str

# ------------------------------------------------------------------ items
MATH = [
    ("A shop sells 3 pens for $12. How much do 7 pens cost at the same rate?", "28"),
    ("What is 15% of 240?", "36"),
    ("A train travels 90 km in 1.5 hours. What is its speed in km/h?", "60"),
    ("If x + 7 = 19, what is x?", "12"),
    ("What is 25 * 4 + 10?", "110"),
    ("A recipe needs 2 cups of flour per 8 servings. How many cups for 20 servings?", "5"),
    ("What is the next number: 2, 6, 18, 54, ...?", "162"),
    ("Half of a number is 33. What is the number?", "66"),
    ("How many minutes are in 2.5 hours?", "150"),
    ("A $80 item is discounted 25%. What is the sale price?", "60"),
]
KNOWLEDGE = [
    ("What is the capital of France?", ["paris"]),
    ("Which planet is known as the Red Planet?", ["mars"]),
    ("What gas do plants primarily absorb for photosynthesis?", ["carbon dioxide", "co2"]),
    ("Who wrote the play 'Romeo and Juliet'?", ["shakespeare", "william shakespeare"]),
    ("What is the chemical symbol for gold?", ["au"]),
    ("Which ocean is the largest by area?", ["pacific", "pacific ocean"]),
    ("What is the boiling point of water at sea level in Celsius?", ["100"]),
    ("Which language is primarily spoken in Brazil?", ["portuguese"]),
    ("What is the tallest mountain above sea level?", ["everest", "mount everest"]),
    ("How many continents are there on Earth?", ["7", "seven"]),
]
INSTRUCTION = [
    ("Reply with exactly three bullet points about the sea. Use '- ' for each bullet.",
     lambda t: len(re.findall(r"^- ", t, re.M)) == 3),
    ("Output a JSON array of exactly two color names. Output only the JSON.",
     lambda t: isinstance(extract_json_array(t), list) and len(extract_json_array(t)) == 2),
    ("Answer in fewer than 10 words: why is the sky blue?",
     lambda t: 0 < len(t.split()) < 10),
    ("Write one sentence that contains the word 'banana' exactly twice.",
     lambda t: t.lower().count("banana") == 2),
    ("Reply with only the single word 'OK'.",
     lambda t: t.strip().strip('.!') == "OK"),
    ("List exactly four primary colors of print (CMYK) as a comma-separated line.",
     lambda t: all(c in t.lower() for c in ("cyan", "magenta", "yellow", "black")) and len(t.split(",")) == 4),
    ("Write a two-line poem. Each line must have exactly five words.",
     lambda t: len([l for l in t.strip().splitlines() if l.strip()]) == 2
     and all(len(l.split()) == 5 for l in t.strip().splitlines() if l.strip())),
    ("Respond in ALL CAPS: what is 2+2?",
     lambda t: t.strip() == t.strip().upper() and "4" in t),
    ("Give a JSON object with keys 'name' and 'age' (age a number). Only JSON.",
     lambda t: isinstance(extract_json(t), dict) and "name" in extract_json(t)
     and isinstance(extract_json(t).get("age"), (int, float))),
    ("Answer with exactly one word: what do bees make?",
     lambda t: len(t.strip().split()) == 1 and "honey" in t.lower()),
]
TOOLUSE = [
    ('Call the tool get_weather for city "Paris". Output only a JSON object with keys "tool" and "arguments".',
     lambda t: _tool_ok(t, "get_weather", {"city"})),
    ('Call search with query "halo grpo". Output only JSON: {"tool": ..., "arguments": {...}}.',
     lambda t: _tool_ok(t, "search", {"query"})),
    ('Use the calculator tool to compute 12*12. Output only the JSON tool call.',
     lambda t: _tool_ok(t, "calculator", None)),
    ('Call send_email to "a@b.com" with subject "Hi". Output only the JSON tool call.',
     lambda t: _tool_ok(t, "send_email", {"to", "subject"})),
    ('Call get_stock_price for symbol "AAPL". Output only the JSON tool call.',
     lambda t: _tool_ok(t, "get_stock_price", {"symbol"})),
    ('Call translate with text "hello" and target "es". Output only the JSON tool call.',
     lambda t: _tool_ok(t, "translate", {"text", "target"})),
    ('Call set_timer for 300 seconds. Output only the JSON tool call.',
     lambda t: _tool_ok(t, "set_timer", None)),
    ('Call lookup_user with id 42. Output only the JSON tool call.',
     lambda t: _tool_ok(t, "lookup_user", {"id"})),
    ('Call create_file with name "notes.txt". Output only the JSON tool call.',
     lambda t: _tool_ok(t, "create_file", {"name"})),
    ('Call convert_currency with amount 100, from "USD", to "EUR". Output only the JSON tool call.',
     lambda t: _tool_ok(t, "convert_currency", {"amount", "from", "to"})),
]


def extract_json_array(text: str):
    if not isinstance(text, str):
        return None
    start = text.find("[")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "[":
            depth += 1
        elif c == "]":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def _tool_ok(text: str, name: str, argkeys: set | None) -> bool:
    obj = extract_json(text)
    if not isinstance(obj, dict):
        return False
    tool = obj.get("tool") or obj.get("name")
    args = obj.get("arguments") or obj.get("parameters") or {}
    if tool != name or not isinstance(args, dict):
        return False
    return argkeys is None or argkeys <= set(args)


def items() -> list[dict]:
    out = []
    for i, (q, a) in enumerate(MATH):
        out.append({"id": f"gen-math-{i}", "category": "math", "question": q, "answer": a})
    for i, (q, acc) in enumerate(KNOWLEDGE):
        out.append({"id": f"gen-knowledge-{i}", "category": "knowledge", "question": q, "accepted": acc})
    for i, (q, _) in enumerate(INSTRUCTION):
        out.append({"id": f"gen-instruction-{i}", "category": "instruction", "question": q})
    for i, (q, _) in enumerate(TOOLUSE):
        out.append({"id": f"gen-tooluse-{i}", "category": "tooluse", "question": q})
    return out


def score(output: str, item: dict) -> bool:
    cat = item["category"]
    t = output.strip()
    if cat == "math":
        nums = re.findall(r"-?\d+(?:\.\d+)?", t.replace(",", ""))
        return bool(nums) and nums[-1] == item["answer"]
    if cat == "knowledge":
        nt = norm_str(t)
        return any(a in nt for a in item["accepted"])
    if cat == "instruction":
        idx = int(item["id"].rsplit("-", 1)[1])
        return bool(INSTRUCTION[idx][1](t))
    if cat == "tooluse":
        idx = int(item["id"].rsplit("-", 1)[1])
        return bool(TOOLUSE[idx][1](t))
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred", required=True)
    args = ap.parse_args()
    by_id = {it["id"]: it for it in items()}
    cats: dict[str, list[bool]] = {}
    for line in open(args.pred, encoding="utf-8"):
        p = json.loads(line)
        it = by_id.get(p["id"])
        if it:
            cats.setdefault(it["category"], []).append(score(p.get("output", ""), it))
    report = {c: sum(v) / len(v) for c, v in cats.items()}
    report["overall"] = sum(sum(v) for v in cats.values()) / sum(len(v) for v in cats.values())
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
