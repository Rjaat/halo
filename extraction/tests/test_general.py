"""Tests for the general-ability check scoring."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from extractkit.general import items, score  # noqa: E402


class TestGeneral(unittest.TestCase):
    def test_item_count(self):
        its = items()
        self.assertEqual(len(its), 40)
        self.assertEqual({i["category"] for i in its},
                         {"math", "knowledge", "instruction", "tooluse"})

    def test_math(self):
        it = items()[0]
        self.assertTrue(score("The answer is 28.", it))
        self.assertTrue(score("28", it))
        self.assertFalse(score("The answer is 29.", it))

    def test_knowledge(self):
        it = next(i for i in items() if i["category"] == "knowledge")
        self.assertTrue(score("The capital is Paris.", it))
        self.assertFalse(score("The capital is Lyon.", it))

    def test_instruction_bullets(self):
        it = next(i for i in items() if i["id"] == "gen-instruction-0")
        self.assertTrue(score("- a\n- b\n- c", it))
        self.assertFalse(score("- a\n- b", it))

    def test_instruction_word_count(self):
        it = next(i for i in items() if i["id"] == "gen-instruction-2")
        self.assertTrue(score("Light scatters blue in the atmosphere.", it))
        self.assertFalse(score(" ".join(["word"] * 12), it))

    def test_tooluse(self):
        it = next(i for i in items() if i["id"] == "gen-tooluse-0")
        self.assertTrue(score('{"tool": "get_weather", "arguments": {"city": "Paris"}}', it))
        self.assertFalse(score('{"tool": "get_weather", "arguments": {}}', it))
        self.assertFalse(score('no json', it))


if __name__ == "__main__":
    unittest.main()
