"""Offline tests for the augmentation acceptance criterion.

A variant is accepted iff fabrication_rate(gold, variant) == 0 — every gold
value must still be supported by the rewritten text. (The API call itself is
not tested here; the criterion is.)
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from extractkit.generator import make_item  # noqa: E402
from extractkit.scorer import fabrication_rate  # noqa: E402


class TestAugmentCriterion(unittest.TestCase):
    def test_boilerplate_variant_accepted(self):
        for i in range(20):
            item = make_item(21, i)
            variant = ("Home / Shop / Cart\n\n" + item["source_text"]
                       + "\n\nYou may also like: Other Product 999 — $42.00")
            self.assertEqual(fabrication_rate(item["gold"], variant), 0.0,
                             f"item {i} fam={item['family']}")

    def test_altered_price_rejected(self):
        item = make_item(21, 0, "product")
        if item["gold"]["price"] is None:
            item = make_item(21, 3, "product")
        self.assertIsNotNone(item["gold"]["price"])
        # replace every digit run in the text -> price no longer supported
        import re
        variant = re.sub(r"\d", "7", item["source_text"])
        self.assertGreater(fabrication_rate(item["gold"], variant), 0.0)

    def test_dropped_requirements_rejected(self):
        item = make_item(21, 1, "job")
        reqs = item["gold"]["requirements"]
        variant = item["source_text"].replace(reqs[0], "")
        self.assertGreater(fabrication_rate(item["gold"], variant), 0.0)


if __name__ == "__main__":
    unittest.main()
