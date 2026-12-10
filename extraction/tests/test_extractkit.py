"""Offline tests for extractkit (stdlib unittest; no GPU, no API keys).

Run:  PYTHONPATH=src python3 -m unittest discover -s tests -v
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from extractkit.generator import generate, make_item  # noqa: E402
from extractkit.reward import reward  # noqa: E402
from extractkit.schemas import FAMILIES, SCHEMAS, validate  # noqa: E402
from extractkit.scorer import extract_json, fabrication_rate, field_f1, score_item  # noqa: E402


class TestGenerator(unittest.TestCase):
    def test_determinism(self):
        a = generate(42, 30)
        b = generate(42, 30)
        self.assertEqual(a, b)
        c = generate(43, 30)
        self.assertNotEqual(a, c)

    def test_gold_valid_all_families(self):
        for fam in FAMILIES:
            for i in range(40):
                item = make_item(7, i, fam)
                self.assertEqual(validate(item["gold"], SCHEMAS[fam]), [],
                                 f"{fam} item {i}: {item['gold']}")

    def test_family_coverage(self):
        fams = {it["family"] for it in generate(1, 60)}
        self.assertEqual(fams, set(FAMILIES))

    def test_gold_recoverable_strings(self):
        # key string values must appear verbatim in the rendered page
        for i in range(30):
            item = make_item(9, i, "product")
            self.assertIn(item["gold"]["name"], item["source_text"])
            item = make_item(9, i, "job")
            self.assertIn(item["gold"]["company"], item["source_text"])
            for r in item["gold"]["requirements"]:
                self.assertIn(r, item["source_text"])
            item = make_item(9, i, "recipe")
            for ing in item["gold"]["ingredients"]:
                self.assertIn(ing, item["source_text"])


class TestExtractJson(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(extract_json('{"a": 1}'), {"a": 1})

    def test_fenced_and_prose(self):
        text = 'Sure! Here is the result:\n```json\n{"a": {"b": "x}y"}}\n```\nHope that helps.'
        self.assertEqual(extract_json(text), {"a": {"b": "x}y"}})

    def test_garbage(self):
        self.assertIsNone(extract_json("no json here"))
        self.assertIsNone(extract_json("{broken"))


class TestScorer(unittest.TestCase):
    def test_perfect_prediction(self):
        for i in range(60):
            item = make_item(3, i)
            out = json.dumps(item["gold"])
            s = score_item(out, item)
            self.assertTrue(s["valid"], s)
            self.assertAlmostEqual(s["f1"], 1.0, places=6, msg=f"item {i}: {s}")
            self.assertAlmostEqual(s["fabrication"], 0.0, places=6,
                                   msg=f"item {i} fam={item['family']}: {s}")

    def test_wrong_values_lower_f1(self):
        item = make_item(3, 0, "product")
        bad = dict(item["gold"])
        bad["name"] = "Totally Different Product 000"
        s = score_item(json.dumps(bad), item)
        self.assertLess(s["f1"], 1.0)

    def test_fabrication_detected(self):
        item = make_item(3, 0, "product")
        bad = dict(item["gold"])
        bad["specs"] = dict(item["gold"]["specs"])
        bad["specs"]["Warranty"] = "zebra unicorn lifetime guarantee"
        rate = fabrication_rate(bad, item["source_text"])
        self.assertGreater(rate, 0.0)

    def test_missing_keys_invalid(self):
        item = make_item(3, 0, "recipe")
        partial = {"name": item["gold"]["name"]}
        s = score_item(json.dumps(partial), item)
        self.assertFalse(s["valid"])

    def test_nulls_match(self):
        item = make_item(11, 2, "job")
        gold = item["gold"]
        self.assertAlmostEqual(field_f1(gold, dict(gold)), 1.0)

    def test_k_notation_salary_supported(self):
        # real-page pattern: "$60-120K USD/year" supports 60000 / 120000
        src = "Full-time, $60-120K USD/year, remote from anywhere."
        pred = {"salary_min": 60000, "salary_max": 120000, "salary_currency": "USD"}
        self.assertEqual(fabrication_rate(pred, src), 0.0)
        pred_bad = {"salary_min": 90000}
        self.assertGreater(fabrication_rate(pred_bad, src), 0.0)


class TestReward(unittest.TestCase):
    def test_bounds_and_ordering(self):
        item = make_item(5, 1, "product")
        perfect = reward(json.dumps(item["gold"]), item)["reward"]
        garbage = reward("I cannot help with that.", item)["reward"]
        self.assertGreaterEqual(perfect, 0.9)
        self.assertLessEqual(perfect, 1.0)
        self.assertGreaterEqual(garbage, 0.0)
        self.assertLess(garbage, perfect)

    def test_invalid_json_penalized(self):
        item = make_item(5, 1, "product")
        broken = reward('{"name": "x"', item)["reward"]
        self.assertLess(broken, 0.5)


if __name__ == "__main__":
    unittest.main()
