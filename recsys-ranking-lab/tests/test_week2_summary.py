"""Tests for the Week 2 intermediate results table (Day 14).

The summary's job is consolidation, so its tests pin the canonical
rows to the numbers the earlier days already published: if a later
change moves user-kNN's Day 8 row or item-kNN's Day 10 rows, the
summary must fail loudly rather than quietly rewrite Week 2's
history. The sweep-best rows are pinned the same way (Days 11/13).
"""

from __future__ import annotations

import unittest

import pandas as pd

from config import RunConfig
from week2_summary import best_model, format_week2_table, run_week2_summary, week2_models


class TestWeek2SummaryTable(unittest.TestCase):
    """Default-split reproduction of the Days 8-13 snapshot rows."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = run_week2_summary(RunConfig())

    def test_all_rows_present(self) -> None:
        self.assertEqual(
            list(self.table.index),
            [
                "popularity",
                "content_based",
                "user_knn_k20",
                "user_knn_k20_shrunk",
                "user_knn_k80",
                "item_cosine_k20",
                "item_pearson_k20",
                "item_adjusted_k20",
                "item_adjusted_k5",
                "item_adjusted_k5_shrunk",
            ],
        )

    def test_canonical_rows_reproduce_daily_snapshots(self) -> None:
        expected = {
            "popularity": 0.1033,  # Day 3
            "content_based": 0.0323,  # Day 4
            "user_knn_k20": 0.0953,  # Day 8
            "item_cosine_k20": 0.0357,  # Day 9
            "item_pearson_k20": 0.0403,  # Day 10
            "item_adjusted_k20": 0.0687,  # Day 10
        }
        for name, p_at_10 in expected.items():
            with self.subTest(model=name):
                self.assertAlmostEqual(
                    self.table.loc[name, "precision@k"], p_at_10, places=4
                )

    def test_sweep_best_rows_reproduce_daily_snapshots(self) -> None:
        expected = {
            "user_knn_k80": 0.1020,  # Day 11 sweep best (user axis)
            "item_adjusted_k5": 0.0873,  # Day 11 sweep best (item axis)
            "user_knn_k20_shrunk": 0.0983,  # Day 13, beta = 10
            "item_adjusted_k5_shrunk": 0.0893,  # Day 13, beta = 5
        }
        for name, p_at_10 in expected.items():
            with self.subTest(model=name):
                self.assertAlmostEqual(
                    self.table.loc[name, "precision@k"], p_at_10, places=4
                )

    def test_no_week2_model_beats_popularity(self) -> None:
        # The honest Week 2 headline, pinned: the best row overall
        # is still the popularity reference.
        self.assertEqual(best_model(self.table), "popularity")

    def test_format_names_best_model(self) -> None:
        text = format_week2_table(self.table, 10)
        self.assertIn("Week 2 intermediate results", text)
        self.assertIn("best on P@10: popularity", text)


class TestBestModel(unittest.TestCase):
    def test_empty_table_rejected(self) -> None:
        with self.assertRaises(ValueError):
            best_model(pd.DataFrame({"precision@k": []}))

    def test_model_set_is_not_empty(self) -> None:
        import numpy as np

        models = week2_models(np.zeros((4, 3)))
        self.assertEqual(len(models), 10)


if __name__ == "__main__":
    unittest.main()
