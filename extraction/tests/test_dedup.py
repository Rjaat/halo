"""Tests for dedup/split (stdlib unittest)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from extractkit.dedup import jaccard_est, minhash, shingles, split_rows  # noqa: E402


def row(text, domain, url=None):
    return {"family": "product", "source_text": text + " x",
            "gold": {"name": "x", "price": None, "currency": None,
                     "availability": None, "specs": {}},
            "provenance": {"domain": domain, "url": url or f"https://{domain}/p"}}


class TestDedup(unittest.TestCase):
    def test_identical_detected(self):
        t = "A wonderful product with many features and a long description " * 10
        a, b = minhash(shingles(t)), minhash(shingles(t))
        self.assertGreaterEqual(jaccard_est(a, b), 0.99)

    def test_disjoint_not_dup(self):
        a = minhash(shingles("alpha beta gamma delta epsilon zeta eta theta iota kappa " * 8))
        b = minhash(shingles("one two three four five six seven eight nine ten " * 8))
        self.assertLess(jaccard_est(a, b), 0.5)

    def test_split_stratified_and_disjoint(self):
        rows = [row(f"unique text number {i} with enough words to shingle properly here", f"d{i % 6}.com",
                    url=f"https://d{i % 6}.com/p{i}")
                for i in range(30)]
        res = split_rows(rows)
        tr = {r["provenance"]["url"] for r in res["train"]}
        ev = {r["provenance"]["url"] for r in res["eval"]}
        self.assertFalse(tr & ev)
        self.assertGreater(len(res["eval"]), 0)
        self.assertGreater(len(res["train"]), 0)
        self.assertEqual(res["report"]["train_rows"] + res["report"]["eval_rows"]
                         + res["report"]["redundant_dropped_from_train"], 30)

    def test_dup_cluster_never_spans_splits(self):
        t = "Identical boilerplate product page content repeated across two domains " * 6
        rows = [row(t, "a.com", url="https://a.com/p"), row(t, "b.com", url="https://b.com/p")]
        rows += [row(f"totally different text about subject {i} with many unique words here", f"d{i}.com",
                     url=f"https://d{i}.com/p") for i in range(8)]
        res = split_rows(rows)
        self.assertEqual(res["report"]["near_dup_pairs"], 1)
        self.assertEqual(res["report"]["redundant_dropped_from_train"], 1)
        tr = {r["provenance"]["url"] for r in res["train"]}
        ev = {r["provenance"]["url"] for r in res["eval"]}
        # the dup pair is either both in eval or represented once in train
        self.assertFalse({"https://a.com/p", "https://b.com/p"} <= (tr | ev) and
                         len({"https://a.com/p", "https://b.com/p"} & tr) == 1 and
                         len({"https://a.com/p", "https://b.com/p"} & ev) == 1)


if __name__ == "__main__":
    unittest.main()
