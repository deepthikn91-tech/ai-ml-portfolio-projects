"""Tests for the Day 15 SVD matrix factorization recommender.

These pin the contract the model promises:

* factor shapes and the effective factor count (clamped to the
  matrix rank available),
* singular values are non-negative and non-increasing, and a full
  factor count reconstructs the centred matrix exactly,
* recommendations never repeat train items, are personalized, and
  are finite for every user,
* a low-rank hand frame with known structure is recovered: an item
  a like-minded user loved scores above an unseen-by-anyone item,
* unseen users fall back to popularity,
* an invalid factor count is rejected at construction, and asking
  for explained variance before fitting is rejected.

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

from data import generate_interactions, train_test_split  # noqa: E402
from models import PopularityRecommender, SVDRecommender  # noqa: E402

SMALL = dict(n_users=60, n_items=40, n_topics=6, interactions_per_user=15, seed=123)


def hand_train() -> pd.DataFrame:
    """Two taste groups with a shared, low-rank rating pattern."""
    rows = []
    # Group A loves items 0-1, dislikes 2-3; group B is the reverse.
    for user in range(4):
        for item, rating in [(0, 5), (1, 5), (2, 1), (3, 1)]:
            rows.append((user, item, rating))
    for user in range(4, 8):
        for item, rating in [(0, 1), (1, 1), (2, 5), (3, 5)]:
            rows.append((user, item, rating))
    # One group-A user also reveals item 4 is a group-A item.
    rows.append((0, 4, 5))
    rows.append((1, 4, 5))
    return pd.DataFrame(rows, columns=["user", "item", "rating"])


class TestFactorization(unittest.TestCase):
    """Factor shapes, singular values and reconstruction."""

    def test_factor_shapes_and_effective_count(self) -> None:
        """Factors are (users, k) and (items, k) with k as requested."""
        model = SVDRecommender(n_factors=5).fit(hand_train())
        self.assertEqual(model.user_factors_.shape, (8, 5))
        self.assertEqual(model.item_factors_.shape, (5, 5))
        self.assertEqual(model.n_factors_effective_, 5)
        self.assertEqual(model.singular_values_.shape, (5,))

    def test_factor_count_clamped_to_rank(self) -> None:
        """Asking for more factors than exist keeps what exists."""
        model = SVDRecommender(n_factors=500).fit(hand_train())
        self.assertLessEqual(
            model.n_factors_effective_, min(model.n_users, model.n_items)
        )
        self.assertEqual(
            model.user_factors_.shape[1], model.n_factors_effective_
        )

    def test_singular_values_sorted_nonnegative(self) -> None:
        """Singular values come out non-negative, non-increasing."""
        model = SVDRecommender(n_factors=5).fit(hand_train())
        values = model.singular_values_
        self.assertTrue((values >= 0).all())
        self.assertTrue((np.diff(values) <= 1e-9).all())

    def test_full_rank_reconstructs_centred_matrix(self) -> None:
        """With every factor kept, reconstruction equals the input."""
        train = hand_train()
        model = SVDRecommender(n_factors=500).fit(train)
        np.testing.assert_allclose(
            model.reconstructed_, model.centred_, atol=1e-8
        )
        self.assertAlmostEqual(model.explained_variance_ratio(), 1.0, places=6)


class TestScoring(unittest.TestCase):
    """Scoring behaviour on generated and hand-built data."""

    def test_group_item_scores_above_neutral_item(self) -> None:
        """Item 4 (loved by group A) beats a group-B item for user 2."""
        model = SVDRecommender(n_factors=2).fit(hand_train())
        scores = model.score(2)
        # User 2 is group A but never rated item 4; users 0-1 did (5s),
        # so its latent factor aligns with group A. Item 2 is a
        # group-B item group A rates 1, so it must score lower.
        self.assertGreater(scores[4], scores[2])

    def test_recommendations_exclude_seen_and_personalize(self) -> None:
        """Lists exclude train items and differ across users."""
        ratings, _, _ = generate_interactions(**SMALL)
        train, _test = train_test_split(ratings, test_fraction=0.2, seed=7)
        model = SVDRecommender(n_factors=10).fit(train)
        seen = set(train[train["user"] == 0]["item"])
        self.assertTrue(seen.isdisjoint(model.recommend(0, n=10)))
        lists = {tuple(model.recommend(u, n=10)) for u in range(20)}
        self.assertGreater(len(lists), 1)
        self.assertEqual(model.score(0).shape, (SMALL["n_items"],))
        self.assertTrue(np.isfinite(model.score(0)).all())

    def test_score_is_user_factor_dot_item_factor(self) -> None:
        """score(user) equals user mean + user_factors @ item_factors.T."""
        model = SVDRecommender(n_factors=3).fit(hand_train())
        expected = model.user_means_[0] + model.user_factors_[0] @ model.item_factors_.T
        np.testing.assert_allclose(model.score(0), expected)


class TestFallbackAndValidation(unittest.TestCase):
    """Fallback and constructor validation."""

    def test_unseen_user_gets_popularity_fallback(self) -> None:
        """An unknown user id receives the popularity ordering."""
        train = hand_train()
        model = SVDRecommender(n_factors=2).fit(train)
        popularity = PopularityRecommender().fit(train)
        np.testing.assert_allclose(model.score(99), popularity.score(99))

    def test_invalid_factor_count_rejected(self) -> None:
        """n_factors below 1 is rejected at construction."""
        with self.assertRaises(ValueError):
            SVDRecommender(n_factors=0)

    def test_explained_variance_before_fit_rejected(self) -> None:
        """Explained variance on an unfitted model is a caller error."""
        with self.assertRaises(ValueError):
            SVDRecommender(n_factors=2).explained_variance_ratio()


if __name__ == "__main__":
    unittest.main()
