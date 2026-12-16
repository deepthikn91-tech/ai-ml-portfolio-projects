"""Data validation tests for the synthetic generator and split (Day 2).

These tests pin down the contract every later model day relies on:

* the ratings frame has the documented schema, rating range, and no
  duplicate user-item pairs,
* generation is deterministic for a fixed seed (and different across
  seeds), with latent factors shaped as documented,
* the popularity structure really is long-tailed, so the popularity
  baseline and the Day 20 bias analysis have something to measure,
* the per-user split keeps every user in train, puts held-out pairs only
  in test, and respects the documented minimum-size rules.

Standard-library ``unittest`` only - the project stays numpy/pandas-only.
Run from the project root: ``python -m unittest discover -s tests -v``
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import generate_interactions, train_test_split  # noqa: E402
from stats import dataset_report, gini, split_report  # noqa: E402

SMALL = dict(n_users=60, n_items=40, n_topics=6, interactions_per_user=15, seed=123)


class TestGenerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ratings, cls.user_prefs, cls.item_topics = generate_interactions(**SMALL)

    def test_schema_and_rating_range(self) -> None:
        self.assertEqual(list(self.ratings.columns), ["user", "item", "rating"])
        self.assertTrue(self.ratings["rating"].between(1, 5).all())
        self.assertTrue((self.ratings["user"] >= 0).all())
        self.assertTrue((self.ratings["user"] < SMALL["n_users"]).all())
        self.assertTrue((self.ratings["item"] >= 0).all())
        self.assertTrue((self.ratings["item"] < SMALL["n_items"]).all())

    def test_no_duplicate_user_item_pairs(self) -> None:
        self.assertFalse(self.ratings.duplicated(subset=["user", "item"]).any())

    def test_interaction_count_per_user(self) -> None:
        per_user = self.ratings.groupby("user").size()
        self.assertEqual(len(per_user), SMALL["n_users"])
        self.assertTrue((per_user == SMALL["interactions_per_user"]).all())

    def test_latent_factor_shapes_and_simplex(self) -> None:
        self.assertEqual(self.user_prefs.shape, (SMALL["n_users"], SMALL["n_topics"]))
        self.assertEqual(self.item_topics.shape, (SMALL["n_items"], SMALL["n_topics"]))
        # Dirichlet draws are probability vectors: rows sum to 1.
        np.testing.assert_allclose(self.user_prefs.sum(axis=1), 1.0, atol=1e-9)
        np.testing.assert_allclose(self.item_topics.sum(axis=1), 1.0, atol=1e-9)

    def test_deterministic_for_same_seed(self) -> None:
        again, _, _ = generate_interactions(**SMALL)
        self.assertTrue(self.ratings.equals(again))

    def test_different_seed_gives_different_data(self) -> None:
        other, _, _ = generate_interactions(**{**SMALL, "seed": SMALL["seed"] + 1})
        self.assertFalse(self.ratings.equals(other))


class TestSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ratings, _, _ = generate_interactions(**SMALL)
        cls.ratings = ratings
        cls.train, cls.test = train_test_split(ratings, test_fraction=0.2, seed=7)

    def test_split_partitions_the_data(self) -> None:
        self.assertEqual(len(self.train) + len(self.test), len(self.ratings))

    def test_no_pair_in_both_splits(self) -> None:
        self.assertEqual(split_report(self.train, self.test)["overlapping_user_item_pairs"], 0)

    def test_every_user_keeps_train_rows(self) -> None:
        self.assertEqual(set(self.train["user"]), set(self.ratings["user"]))

    def test_users_with_enough_history_get_test_rows(self) -> None:
        # SMALL gives every user 15 interactions (>= 5), so all get a holdout.
        self.assertEqual(set(self.test["user"]), set(self.ratings["user"]))

    def test_split_is_deterministic(self) -> None:
        train2, test2 = train_test_split(self.ratings, test_fraction=0.2, seed=7)
        self.assertTrue(self.train.equals(train2))
        self.assertTrue(self.test.equals(test2))


class TestStats(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ratings, _, _ = generate_interactions()  # default size
        cls.report = dataset_report(cls.ratings)

    def test_report_matches_frame(self) -> None:
        self.assertEqual(self.report["n_users"], self.ratings["user"].nunique())
        self.assertEqual(self.report["n_items"], self.ratings["item"].nunique())
        self.assertEqual(self.report["n_interactions"], len(self.ratings))
        self.assertEqual(
            sum(self.report["rating_distribution"].values()), len(self.ratings)
        )
        self.assertEqual(self.report["duplicate_user_item_pairs"], 0)

    def test_density_in_unit_interval(self) -> None:
        self.assertGreater(self.report["density"], 0.0)
        self.assertLess(self.report["density"], 1.0)

    def test_popularity_is_long_tailed(self) -> None:
        # The Zipf popularity draw means the top decile of items must take
        # clearly more than a flat 10% share of interactions.
        self.assertGreater(self.report["top_10pct_item_share"], 0.15)
        self.assertGreater(self.report["item_count_gini"], 0.1)

    def test_gini_endpoints(self) -> None:
        self.assertAlmostEqual(gini(np.full(10, 3.0)), 0.0)
        self.assertAlmostEqual(gini(np.array([0.0] * 9 + [10.0])), 0.9)


if __name__ == "__main__":
    unittest.main()
