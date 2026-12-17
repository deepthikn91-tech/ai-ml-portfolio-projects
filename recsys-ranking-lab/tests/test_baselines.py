"""Tests for the Day 3 baselines and the comparison harness.

These pin the contract the Week 1 baselines promise:

* random scores are reproducible for a fixed seed, change with the
  seed, and recommendations never repeat a user's train items,
* most-recent ranks an item by its last position in the train stream,
  so on a hand-built frame the ordering is exactly known,
* the harness scores every model on the same users, returns metrics
  in [0, 1], and keeps the caller's row order,
* on the default dataset the popularity reference scores at least the
  random floor on Precision@10 (checked as a mean over users, the
  property the README snapshot reports).

Standard-library ``unittest`` only. Run from the project root:
``python -m unittest discover -s tests -v``
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from compare_baselines import compare_models, default_baselines, evaluate_model  # noqa: E402
from data import generate_interactions, train_test_split  # noqa: E402
from models import MostRecentRecommender, PopularityRecommender, RandomRecommender  # noqa: E402

SMALL = dict(n_users=60, n_items=40, n_topics=6, interactions_per_user=15, seed=123)


def small_split():
    ratings, _, _ = generate_interactions(**SMALL)
    return train_test_split(ratings, test_fraction=0.2, seed=7)


class TestRandomRecommender(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train, cls.test = small_split()

    def test_deterministic_for_same_seed(self) -> None:
        a = RandomRecommender(seed=5).fit(self.train)
        b = RandomRecommender(seed=5).fit(self.train)
        np.testing.assert_array_equal(a.score(0), b.score(0))
        self.assertEqual(a.recommend(0, n=10), b.recommend(0, n=10))

    def test_different_seed_gives_different_scores(self) -> None:
        a = RandomRecommender(seed=5).fit(self.train)
        b = RandomRecommender(seed=6).fit(self.train)
        self.assertFalse(np.array_equal(a.score(0), b.score(0)))

    def test_recommendations_exclude_seen_items(self) -> None:
        model = RandomRecommender().fit(self.train)
        seen = set(self.train[self.train["user"] == 0]["item"])
        self.assertTrue(seen.isdisjoint(model.recommend(0, n=10)))


class TestMostRecentRecommender(unittest.TestCase):
    def test_last_appearance_defines_the_order(self) -> None:
        # Last appearances: item 0 at row 4, item 2 at row 3, item 1 at row 2.
        train = pd.DataFrame(
            {"user": [0, 0, 0, 1, 1], "item": [1, 0, 1, 2, 0], "rating": [3] * 5}
        )
        model = MostRecentRecommender().fit(train)
        scores = model.score(0)
        self.assertGreater(scores[0], scores[2])
        self.assertGreater(scores[2], scores[1])
        # A fresh user (no seen items) is served newest first.
        self.assertEqual(model.recommend(99, n=3), [0, 2, 1])

    def test_scores_are_normalised(self) -> None:
        train, _ = small_split()
        model = MostRecentRecommender().fit(train)
        scores = model.score(0)
        self.assertGreaterEqual(scores.min(), 0.0)
        self.assertAlmostEqual(scores.max(), 1.0)


class TestComparisonHarness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train, cls.test = small_split()
        cls.table = compare_models(default_baselines(), cls.train, cls.test, k=10)

    def test_table_shape_and_order(self) -> None:
        self.assertEqual(list(self.table.index), ["random", "most_recent", "popularity"])
        for col in ("precision@k", "recall@k", "hit_rate@k", "coverage@k"):
            self.assertIn(col, self.table.columns)

    def test_metrics_are_in_unit_interval(self) -> None:
        for col in ("precision@k", "recall@k", "hit_rate@k", "coverage@k"):
            self.assertTrue(self.table[col].between(0.0, 1.0).all(), col)

    def test_all_models_scored_on_same_users(self) -> None:
        self.assertEqual(self.table["n_users"].nunique(), 1)
        self.assertEqual(int(self.table["n_users"].iloc[0]), self.test["user"].nunique())

    def test_random_coverage_reflects_single_ordering(self) -> None:
        # Random scores are drawn once in fit, so every user gets the
        # same ordering minus seen items: coverage stays well below 1
        # even across 60 users, unlike a per-user random draw.
        coverage = self.table.loc["random", "coverage@k"]
        self.assertGreater(coverage, 10 / SMALL["n_items"])
        self.assertLess(coverage, 1.0)

    def test_evaluate_model_handles_empty_test(self) -> None:
        model = PopularityRecommender().fit(self.train)
        empty = self.test.iloc[0:0]
        result = evaluate_model(model, empty, n_items=SMALL["n_items"], k=10)
        self.assertEqual(result["n_users"], 0)
        self.assertEqual(result["precision@k"], 0.0)


class TestDefaultDatasetOrdering(unittest.TestCase):
    def test_popularity_beats_random_floor_on_precision(self) -> None:
        ratings, _, _ = generate_interactions()
        train, test = train_test_split(ratings)
        table = compare_models(default_baselines(), train, test, k=10)
        self.assertGreaterEqual(
            table.loc["popularity", "precision@k"],
            table.loc["random", "precision@k"],
        )


if __name__ == "__main__":
    unittest.main()
