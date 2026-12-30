"""Tests for the Day 16 SVD factor-count sweep and interpretability.

These pin the contract the sweep promises:

* sweep validation rejects single, duplicate and non-positive
  factor-count lists before any model is fitted,
* the sweep reproduces the daily snapshots it connects: Day 15's
  20-factor row (P@10 0.0417) and Day 16's 1-factor row (P@10
  0.1033, tying popularity) on the default split,
* retained energy rises monotonically with the factor count while
  precision does not - truncation is the regularizer,
* the best factor count on the default split is 1, with ties
  breaking toward the smaller count,
* factor 0 is a popularity factor: its item loadings correlate
  strongly with item interaction counts and its top-10 items are
  exactly popularity's top-10, while no early factor aligns with
  any single true topic (max absolute topic correlation < 0.25),
* topic-correlation tables have the right shape and range, and
  malformed topic matrices are rejected.

Standard-library ``unittest`` only. Run from the project root:
``python -m unittest discover -s tests -v``
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import RunConfig, build_dataset  # noqa: E402
from models import PopularityRecommender, SVDRecommender  # noqa: E402
from sweep_svd import (  # noqa: E402
    best_factor_count,
    factor_popularity_correlations,
    factor_topic_correlations,
    interpretability_table,
    run_sweep,
    top_items_for_factor,
    validate_factor_counts,
)


class TestValidation(unittest.TestCase):
    """Sweep-input validation."""

    def test_valid_counts_pass_through(self) -> None:
        """A normal sweep is returned unchanged as a tuple of ints."""
        self.assertEqual(validate_factor_counts((1, 2, 5)), (1, 2, 5))

    def test_single_count_rejected(self) -> None:
        """One count is not a sweep."""
        with self.assertRaises(ValueError):
            validate_factor_counts((20,))

    def test_duplicate_counts_rejected(self) -> None:
        """Duplicates would silently rerun the same model."""
        with self.assertRaises(ValueError):
            validate_factor_counts((5, 5, 10))

    def test_non_positive_counts_rejected(self) -> None:
        """Zero and negative factor counts are caller errors."""
        with self.assertRaises(ValueError):
            validate_factor_counts((0, 5))
        with self.assertRaises(ValueError):
            validate_factor_counts((-1, 5))


class DefaultSplit:
    """Shared default-split fixtures, built once per test class."""

    config = None
    train = None
    test = None
    item_topics = None
    sweep = None

    @classmethod
    def build(cls) -> None:
        """Build the default dataset and sweep once, then reuse them."""
        if cls.sweep is None:
            cls.config = RunConfig()
            _r, cls.train, cls.test, _p, cls.item_topics = build_dataset(
                cls.config
            )
            cls.sweep = run_sweep(cls.train, cls.test, k=cls.config.k)


class TestSweep(DefaultSplit, unittest.TestCase):
    """The sweep table on the default split."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build the shared default-split sweep."""
        cls.build()

    def row(self, n_factors: int):
        """The sweep row for one factor count (popularity is 0)."""
        return self.sweep[self.sweep["n_factors"] == n_factors].iloc[0]

    def test_sweep_shape_and_reference(self) -> None:
        """One popularity row plus one row per swept factor count."""
        self.assertEqual(len(self.sweep), 8)
        self.assertAlmostEqual(
            float(self.row(0)["precision@k"]), 0.1033, places=4
        )

    def test_day15_row_reproduced(self) -> None:
        """The 20-factor row reproduces Day 15's snapshot exactly."""
        row = self.row(20)
        self.assertAlmostEqual(float(row["precision@k"]), 0.0417, places=4)
        self.assertAlmostEqual(float(row["coverage@k"]), 0.8750, places=4)
        self.assertAlmostEqual(float(row["energy"]), 0.5622, places=4)

    def test_one_factor_ties_popularity(self) -> None:
        """At 1 factor SVD matches popularity's P@10 and coverage."""
        row = self.row(1)
        self.assertAlmostEqual(float(row["precision@k"]), 0.1033, places=4)
        self.assertAlmostEqual(float(row["coverage@k"]), 0.1000, places=4)

    def test_energy_rises_precision_falls(self) -> None:
        """Energy is monotonic in factors; precision is not rewarded."""
        svd = self.sweep[self.sweep["model"] == "svd"].sort_values(
            "n_factors"
        )
        energies = svd["energy"].to_numpy()
        self.assertTrue((np.diff(energies) > 0).all())
        precisions = svd["precision@k"].to_numpy()
        self.assertGreater(precisions[0], precisions[-1])
        self.assertAlmostEqual(float(precisions[0]), 0.1033, places=4)
        self.assertAlmostEqual(float(precisions[-1]), 0.0270, places=4)

    def test_best_factor_count_is_one(self) -> None:
        """The sweep's winner on the default split is a single factor."""
        self.assertEqual(best_factor_count(self.sweep), 1)

    def test_best_factor_count_empty_table_rejected(self) -> None:
        """A table with no SVD rows has no best count to report."""
        only_pop = self.sweep[self.sweep["model"] == "popularity"]
        with self.assertRaises(ValueError):
            best_factor_count(only_pop)


class TestInterpretability(DefaultSplit, unittest.TestCase):
    """Factor diagnostics against popularity and the true topics."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build the shared dataset and a 5-factor fit."""
        cls.build()
        cls.model = SVDRecommender(n_factors=5).fit(cls.train)

    def test_factor_zero_is_popularity(self) -> None:
        """Factor 0 correlates strongly with item interaction counts."""
        corr = factor_popularity_correlations(self.model)
        self.assertEqual(corr.shape, (5,))
        self.assertGreater(abs(float(corr[0])), 0.8)
        self.assertAlmostEqual(float(corr[0]), 0.870, places=2)

    def test_factor_zero_top_items_are_popularity_top_items(self) -> None:
        """Factor 0's top-10 items coincide with popularity's top-10."""
        popularity = PopularityRecommender().fit(self.train)
        pop_top = [
            int(i)
            for i in np.argsort(-popularity.popularity_)[:10]
        ]
        self.assertEqual(top_items_for_factor(self.model, 0, n=10), pop_top)

    def test_no_early_factor_is_a_single_topic(self) -> None:
        """Every early factor's best topic correlation stays weak."""
        corr = factor_topic_correlations(self.model, self.item_topics)
        self.assertEqual(corr.shape, (5, self.item_topics.shape[1]))
        self.assertTrue((np.abs(corr) <= 1.0 + 1e-9).all())
        self.assertLess(float(np.max(np.abs(corr))), 0.25)

    def test_topic_correlations_reject_bad_shapes(self) -> None:
        """Wrong-row or non-2-D topic matrices are caller errors."""
        with self.assertRaises(ValueError):
            factor_topic_correlations(self.model, np.zeros((3, 4)))
        with self.assertRaises(ValueError):
            factor_topic_correlations(self.model, np.zeros(5))

    def test_top_items_rejects_bad_arguments(self) -> None:
        """Out-of-range factors and non-positive n are rejected."""
        with self.assertRaises(ValueError):
            top_items_for_factor(self.model, 99)
        with self.assertRaises(ValueError):
            top_items_for_factor(self.model, 0, n=0)

    def test_interpretability_table_rows(self) -> None:
        """One row per factor, energy shares positive and shrinking."""
        table = interpretability_table(
            self.train, self.item_topics, n_factors=5
        )
        self.assertEqual(len(table), 5)
        self.assertTrue((table["energy_share"] > 0).all())
        self.assertTrue(
            (np.diff(table["singular_value"].to_numpy()) <= 1e-9).all()
        )
        first = table.iloc[0]
        self.assertGreater(abs(float(first["popularity_corr"])), 0.8)
        self.assertLess(float(first["max_abs_topic_corr"]), 0.25)
        # Energy shares of the kept factors cannot exceed the whole.
        self.assertLessEqual(float(table["energy_share"].sum()), 1.0)


if __name__ == "__main__":
    unittest.main()
