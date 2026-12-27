"""Tests for Day 13 similarity shrinkage and sparse-user handling.

These pin the contract the day promises:

* the shrink factor is ``n_co / (n_co + beta)`` - 1.0 at beta 0,
  0.5 when ``n_co == beta``, 0.0 for a pair with no co-ratings,
  and decreasing in beta for any fixed count,
* ``shrinkage=0`` reproduces the Days 8-10 models exactly, on the
  hand frame and on the generated split (Day 8's 0.0953),
* a similarity backed by many co-ratings survives shrinkage far
  better than one backed by a single co-rating,
* negative shrinkage is rejected by both models and the helpers,
* a sweep without beta=0 is rejected (no unshrunk baseline, no
  claim), as are duplicate / single-value sweeps,
* truncation keeps at most ``keep`` earliest interactions per user
  and rejects ``keep < 1``,
* ``best_beta`` breaks ties toward the smaller beta.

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

from compare_baselines import evaluate_model  # noqa: E402
from data import generate_interactions, train_test_split  # noqa: E402
from models import ItemKNNRecommender, UserKNNRecommender  # noqa: E402
from shrinkage import (  # noqa: E402
    best_beta,
    shrink_factor,
    sparse_user_table,
    sweep_shrinkage,
    truncate_train,
    validate_betas,
)

SMALL = dict(n_users=60, n_items=40, n_topics=6, interactions_per_user=15, seed=123)


def hand_train() -> pd.DataFrame:
    """Users 0/1 agree on many items; user 2 shares exactly one with 0."""
    rows = {"user": [], "item": [], "rating": []}
    for item in range(10):
        rating = 5 if item % 2 == 0 else 4
        rows["user"] += [0, 1]
        rows["item"] += [item, item]
        rows["rating"] += [rating, rating]
    rows["user"] += [0, 2]
    rows["item"] += [10, 10]
    rows["rating"] += [5, 5]
    for item in range(11, 20):
        rows["user"] += [2]
        rows["item"] += [item]
        rows["rating"] += [1]
    return pd.DataFrame(rows)


class TestShrinkFactor(unittest.TestCase):
    """The factor formula and its edge cases."""

    def test_formula_points(self) -> None:
        """beta=0 is identity, n_co=beta halves, zero count is zero."""
        self.assertEqual(shrink_factor(7, 0.0), 1.0)
        self.assertAlmostEqual(shrink_factor(10, 10.0), 0.5)
        self.assertEqual(shrink_factor(0, 10.0), 0.0)
        self.assertEqual(shrink_factor(0, 0.0), 0.0)

    def test_decreasing_in_beta(self) -> None:
        """For a fixed count, a larger beta shrinks harder."""
        factors = [shrink_factor(8, b) for b in (0.0, 4.0, 16.0, 64.0)]
        self.assertEqual(factors, sorted(factors, reverse=True))

    def test_invalid_arguments_rejected(self) -> None:
        """Negative beta or count raises instead of shrinking silently."""
        with self.assertRaises(ValueError):
            shrink_factor(3, -1.0)
        with self.assertRaises(ValueError):
            shrink_factor(-1, 1.0)


class TestModelShrinkage(unittest.TestCase):
    """Shrinkage inside the two kNN models."""

    def test_zero_shrinkage_reproduces_unshrunk(self) -> None:
        """shrinkage=0 gives the identical similarity matrix to Day 8."""
        train = hand_train()
        plain = UserKNNRecommender(n_neighbors=2).fit(train)
        explicit = UserKNNRecommender(n_neighbors=2, shrinkage=0.0).fit(train)
        np.testing.assert_allclose(plain.similarity_, explicit.similarity_)

    def test_well_supported_similarity_survives(self) -> None:
        """The 10-co-rating pair keeps more similarity than the 1-pair."""
        train = hand_train()
        model = UserKNNRecommender(n_neighbors=2, shrinkage=10.0).fit(train)
        raw = UserKNNRecommender(n_neighbors=2).fit(train)
        kept_many = model.similarity_[0, 1] / raw.similarity_[0, 1]
        kept_one = model.similarity_[0, 2] / raw.similarity_[0, 2]
        self.assertGreater(kept_many, kept_one)
        self.assertAlmostEqual(kept_many, 10 / 20)
        self.assertAlmostEqual(kept_one, 1 / 11)

    def test_negative_shrinkage_rejected(self) -> None:
        """Both models reject a negative shrinkage at construction."""
        with self.assertRaises(ValueError):
            UserKNNRecommender(shrinkage=-1.0)
        with self.assertRaises(ValueError):
            ItemKNNRecommender(shrinkage=-0.5)

    def test_item_shrinkage_zero_diagonal_and_bounded(self) -> None:
        """Shrunk item similarities stay signed-bounded, zero diagonal."""
        ratings, _, _ = generate_interactions(**SMALL)
        train, _test = train_test_split(ratings, test_fraction=0.2, seed=7)
        model = ItemKNNRecommender(
            similarity="adjusted_cosine", shrinkage=25.0
        ).fit(train)
        sim = model.similarity_
        np.testing.assert_allclose(np.diag(sim), 0.0)
        self.assertLessEqual(float(np.abs(sim).max()), 1.0)

    def test_default_split_reproduces_day8(self) -> None:
        """beta=0 user-kNN on the default split is Day 8's 0.0953."""
        ratings, _, _ = generate_interactions(
            n_users=300, n_items=200, n_topics=12,
            interactions_per_user=30, seed=42,
        )
        train, test = train_test_split(ratings, test_fraction=0.2, seed=7)
        model = UserKNNRecommender(n_neighbors=20, shrinkage=0.0).fit(train)
        result = evaluate_model(model, test, n_items=200, k=10)
        self.assertAlmostEqual(result["precision@k"], 0.0953, places=4)


class TestSweepAndSparse(unittest.TestCase):
    """Sweep validation, tie-breaking, and train truncation."""

    def test_validate_betas(self) -> None:
        """Sweeps need >= 2 distinct non-negative betas including 0."""
        self.assertEqual(validate_betas([0, 5]), (0.0, 5.0))
        for bad in ([5, 10], [0], [0, 0], [0, -1]):
            with self.assertRaises(ValueError):
                validate_betas(bad)

    def test_truncate_train(self) -> None:
        """Truncation caps every user at keep rows, earliest first."""
        ratings, _, _ = generate_interactions(**SMALL)
        train, _test = train_test_split(ratings, test_fraction=0.2, seed=7)
        thin = truncate_train(train, 3)
        self.assertTrue((thin.groupby("user").size() <= 3).all())
        first = train[train["user"] == 0].head(3)["item"].tolist()
        self.assertEqual(thin[thin["user"] == 0]["item"].tolist(), first)
        with self.assertRaises(ValueError):
            truncate_train(train, 0)

    def test_best_beta_tie_breaks_small(self) -> None:
        """Equal precision at two betas resolves to the smaller one."""
        table = pd.DataFrame(
            {"beta": [0.0, 5.0, 10.0], "precision@k": [0.08, 0.09, 0.09]},
            index=["user_knn beta=0", "user_knn beta=5", "user_knn beta=10"],
        )
        self.assertEqual(best_beta(table, "user_knn"), 5.0)

    def test_tables_run_on_small_data(self) -> None:
        """Both tables build on the small split and carry the raw rows."""
        ratings, _, _ = generate_interactions(**SMALL)
        train, test = train_test_split(ratings, test_fraction=0.2, seed=7)
        sweep = sweep_shrinkage(train, test, betas=(0.0, 10.0), k=5)
        self.assertIn("user_knn beta=0", sweep.index)
        self.assertIn("item_adjusted beta=10", sweep.index)
        sparse = sparse_user_table(train, test, keeps=(3, 12), beta=10.0, k=5)
        self.assertIn("keep=3 user_knn raw", sparse.index)
        self.assertIn("keep=12 user_knn shrunk", sparse.index)


if __name__ == "__main__":
    unittest.main()
