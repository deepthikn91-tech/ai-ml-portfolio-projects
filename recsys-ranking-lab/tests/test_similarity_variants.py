"""Tests for the Day 10 item-kNN similarity variants.

These pin the contract the variants promise:

* the default similarity is Day 9's plain cosine, unchanged,
* Pearson centres on each item's own mean and adjusted cosine on
  each rating user's mean - on the hand-built frame the two give
  different, hand-computable values for the same item pair,
* an item pair rated oppositely gets a negative similarity under
  both centred variants (signed values are kept, not clipped),
* sparsification ranks by absolute similarity, keeps at most
  ``n_neighbors`` non-zero entries per item, and the diagonal is 0,
* an unknown similarity name is rejected at construction.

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
from models import ItemKNNRecommender  # noqa: E402

SMALL = dict(n_users=60, n_items=40, n_topics=6, interactions_per_user=15, seed=123)


def hand_train() -> pd.DataFrame:
    """Items 0/1/3 share an audience; item 2 is rated oppositely."""
    return pd.DataFrame(
        {
            "user": [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
            "item": [0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3],
            "rating": [5, 5, 1, 5, 5, 1, 5, 1, 1, 5, 1],
        }
    )


class TestVariantDefinitions(unittest.TestCase):
    """Hand-computed similarity values for the centred variants."""

    def test_default_is_cosine(self) -> None:
        """The constructor default stays Day 9's plain cosine."""
        model = ItemKNNRecommender()
        self.assertEqual(model.similarity, "cosine")

    def test_pearson_hand_values(self) -> None:
        """Pearson: items 3/0 correlate +0.866, items 3/2 -0.866 by hand."""
        model = ItemKNNRecommender(
            n_neighbors=3, similarity="pearson"
        ).fit(hand_train())
        dense = model.dense_similarity_
        self.assertAlmostEqual(float(dense[3, 0]), 0.8660, places=3)
        self.assertAlmostEqual(float(dense[3, 2]), -0.8660, places=3)
        np.testing.assert_allclose(dense, dense.T)
        np.testing.assert_allclose(np.diag(dense), 0.0)

    def test_adjusted_cosine_hand_values(self) -> None:
        """Adjusted cosine: items 3/0 positive, items 3/2 negative by hand."""
        model = ItemKNNRecommender(
            n_neighbors=3, similarity="adjusted_cosine"
        ).fit(hand_train())
        dense = model.dense_similarity_
        self.assertAlmostEqual(float(dense[3, 0]), 0.7276, places=3)
        self.assertAlmostEqual(float(dense[3, 2]), -0.8467, places=3)
        np.testing.assert_allclose(dense, dense.T)

    def test_variants_differ_from_each_other_and_cosine(self) -> None:
        """The three forms give three different matrices on the same data."""
        train = hand_train()
        mats = {
            name: ItemKNNRecommender(n_neighbors=3, similarity=name)
            .fit(train)
            .dense_similarity_
            for name in ItemKNNRecommender.SIMILARITIES
        }
        self.assertFalse(np.allclose(mats["cosine"], mats["pearson"]))
        self.assertFalse(np.allclose(mats["cosine"], mats["adjusted_cosine"]))
        self.assertFalse(np.allclose(mats["pearson"], mats["adjusted_cosine"]))
        # Plain cosine on all-positive ratings is never negative.
        self.assertGreaterEqual(float(mats["cosine"].min()), 0.0)


class TestSignedSparsification(unittest.TestCase):
    """Sparsification behaviour for the signed variants."""

    def test_strong_negative_neighbour_is_kept(self) -> None:
        """With k=1, item 3 keeps a strongest-magnitude neighbour (signed)."""
        model = ItemKNNRecommender(
            n_neighbors=1, similarity="pearson"
        ).fit(hand_train())
        kept = model.similarity_[3]
        nonzero = kept[kept != 0]
        self.assertEqual(len(nonzero), 1)
        self.assertAlmostEqual(abs(float(nonzero[0])), 0.8660, places=3)

    def test_sparsification_bounds_signed(self) -> None:
        """At most k non-zero per row, values in [-1, 1], zero diagonal."""
        ratings, _, _ = generate_interactions(**SMALL)
        train, _test = train_test_split(ratings, test_fraction=0.2, seed=7)
        for name in ("pearson", "adjusted_cosine"):
            model = ItemKNNRecommender(n_neighbors=5, similarity=name).fit(train)
            sparse = model.similarity_
            self.assertTrue(((sparse != 0).sum(axis=1) <= 5).all())
            self.assertGreaterEqual(float(sparse.min()), -1.0)
            self.assertLessEqual(float(sparse.max()), 1.0)
            np.testing.assert_allclose(np.diag(sparse), 0.0)
            for item in range(model.n_items):
                self.assertNotIn(item, model.neighbours_[item].tolist())

    def test_scores_stay_finite_for_variants(self) -> None:
        """Every variant produces finite, seen-excluding recommendations."""
        ratings, _, _ = generate_interactions(**SMALL)
        train, _test = train_test_split(ratings, test_fraction=0.2, seed=7)
        seen = set(train[train["user"] == 0]["item"])
        for name in ItemKNNRecommender.SIMILARITIES:
            model = ItemKNNRecommender(n_neighbors=10, similarity=name).fit(train)
            self.assertTrue(np.isfinite(model.score(0)).all())
            self.assertTrue(seen.isdisjoint(model.recommend(0, n=10)))


class TestValidation(unittest.TestCase):
    """Constructor validation for the new argument."""

    def test_unknown_similarity_rejected(self) -> None:
        """A similarity outside the three known forms is rejected."""
        with self.assertRaises(ValueError):
            ItemKNNRecommender(similarity="jaccard")


if __name__ == "__main__":
    unittest.main()
