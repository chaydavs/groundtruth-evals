"""Tests: determinism, planted-discrepancy coverage, scorer correctness.

Run from groundtruth/:  python3 -m unittest discover -s tests -v
"""
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.runner import AnthropicModel, CarefulMockModel, MockModel, run_suite
from scoring.deterministic import score_extract, score_reconcile, summarize
from world.generator import DISCREPANCY_TYPES, generate_suite


class TestDeterminism(unittest.TestCase):
    def test_same_seed_same_cases(self):
        a = [c.to_json() for c in generate_suite("extract", 30, seed=42)]
        b = [c.to_json() for c in generate_suite("extract", 30, seed=42)]
        self.assertEqual(a, b)

    def test_different_seed_differs(self):
        a = [c.to_json() for c in generate_suite("reconcile", 30, seed=42)]
        b = [c.to_json() for c in generate_suite("reconcile", 30, seed=7)]
        self.assertNotEqual(a, b)

    def test_suite_sizes(self):
        self.assertEqual(len(generate_suite("extract", 30)), 30)
        self.assertEqual(len(generate_suite("reconcile", 30)), 30)


class TestPlantedDiscrepancies(unittest.TestCase):
    def test_reconcile_covers_all_five_types(self):
        cases = generate_suite("reconcile", 30, seed=42)
        seen = {d["type"] for c in cases for d in c.discrepancies}
        self.assertEqual(seen, set(DISCREPANCY_TYPES))
        for c in cases:
            self.assertEqual(len(c.discrepancies), 1)
            self.assertGreater(c.discrepancies[0]["dollar_impact"], 0)

    def test_extract_plants_duplicates_and_unit_traps(self):
        cases = generate_suite("extract", 30, seed=42)
        types = [d["type"] for c in cases for d in c.discrepancies]
        self.assertIn("duplicate_line", types)
        self.assertIn("unit_mismatch", types)

    def test_invoice_total_differs_from_truth_when_planted(self):
        # Reconcile: paying the invoice blindly must lose money on planted cases
        # (except missing_item, where invoice total equals payable).
        for c in generate_suite("reconcile", 30, seed=42):
            if c.discrepancies[0]["type"] in ("duplicate_line", "price_change",
                                              "unit_mismatch", "conflicting_count"):
                self.assertGreater(c.ground_truth["invoice_total"],
                                   c.ground_truth["payable_total"])


class TestScorers(unittest.TestCase):
    def test_perfect_extract_scores_exact(self):
        case = generate_suite("extract", 1, seed=42)[0]
        perfect = [{k: ln[k] for k in ("item", "qty", "unit", "unit_price")}
                   for ln in case.ground_truth["lines"]]
        s = score_extract(perfect, case.ground_truth)
        self.assertTrue(s["exact"])
        self.assertEqual(s["dollar_error"], 0)
        self.assertEqual(s["f1"], 1.0)

    def test_duplicate_line_penalized(self):
        case = generate_suite("extract", 1, seed=42)[0]
        perfect = [{k: ln[k] for k in ("item", "qty", "unit", "unit_price")}
                   for ln in case.ground_truth["lines"]]
        s = score_extract(perfect + [dict(perfect[0])], case.ground_truth)
        self.assertFalse(s["exact"])
        self.assertGreater(s["dollar_error"], 0)
        self.assertLess(s["precision"], 1.0)

    def test_perfect_reconcile_scores_exact(self):
        case = generate_suite("reconcile", 1, seed=42)[0]
        pred = {"payable_total": case.ground_truth["payable_total"],
                "flagged": [{"type": d["type"], "item": d["item"]}
                            for d in case.discrepancies]}
        s = score_reconcile(pred, case.ground_truth)
        self.assertTrue(s["exact"])
        self.assertEqual(s["dollar_error"], 0)

    def test_naive_mock_loses_money_and_misses_duplicates(self):
        cases = generate_suite("reconcile", 30, seed=42)
        summary = summarize(run_suite(MockModel(), cases))
        self.assertGreater(summary["mean_dollar_error"], 0)
        self.assertEqual(summary["duplicate_detection_rate"], 0.0)

    def test_careful_mock_catches_duplicates(self):
        cases = generate_suite("reconcile", 30, seed=42)
        summary = summarize(run_suite(CarefulMockModel(), cases))
        self.assertEqual(summary["duplicate_detection_rate"], 1.0)


class TestAdapterGuards(unittest.TestCase):
    def test_stub_refuses_without_key(self):
        os.environ.pop("ANTHROPIC_API_KEY", None)
        case = generate_suite("extract", 1)[0]
        with self.assertRaises(RuntimeError):
            AnthropicModel("claude-test").extract(case)

    def test_stub_refuses_without_approval(self):
        os.environ["ANTHROPIC_API_KEY"] = "test-only-not-real"
        try:
            case = generate_suite("extract", 1)[0]
            with self.assertRaises(RuntimeError):
                AnthropicModel("claude-test").extract(case)
        finally:
            os.environ.pop("ANTHROPIC_API_KEY", None)


if __name__ == "__main__":
    unittest.main()
