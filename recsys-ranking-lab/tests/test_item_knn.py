"""Tests for the Day 9 item-based kNN recommender.

These pin the contract the model promises:

* an item's top neighbour is the item most similarly rated, and an
  item is never its own neighbour,
* top-k sparsification keeps at most ``n_neighbors`` non-zero
  similarities per item, all in [0, 1] with a zero diagonal,
* an unseen item similar to items a user loved scores near that
  user's ratings for those neighbours,
* recommendations never repeat train items and are personalized,
* unseen users fall back to popularity,
* an invalid neighbourhood size is rejected at construction.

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
from models import ItemKNNRecommender, PopularityRecommender  # noqa: E402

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


class TestNeighbourhoods(unittest.TestCase):
    """Neighbour structure and sparsification on the hand-built frame."""

    def test_similar_item_is_top_neighbour(self) -> None:
        """Item 3's closest neighbour is item 0 or 1, never item 2."""
        model = ItemKNNRecommender(n_neighbors=2).fit(hand_train())
        top = int(model.neighbours_[3][0])
        self.assertIn(top, (0, 1))
        self.assertNotEqual(top, 2)

    def test_item_is_never_own_neighbour(self) -> None:
        """No item appears in its own neighbour list."""
        model = ItemKNNRecommender(n_neighbors=2).fit(hand_train())
        for item in range(model.n_items):
            self.assertNotIn(item, model.neighbours_[item].tolist())

    def test_sparsification_bounds(self) -> None:
        """At most k non-zero similarities per row, in [0, 1], zero diagonal."""
        model = ItemKNNRecommender(n_neighbors=2).fit(hand_train())
        sparse = model.similarity_
        nonzero_per_row = (sparse > 0).sum(axis=1)
        self.assertTrue((nonzero_per_row <= 2).all())
        np.testing.assert_allclose(np.diag(sparse), 0.0)
        self.assertGreaterEqual(float(sparse.min()), 0.0)
        self.assertLessEqual(float(sparse.max()), 1.0)
        # The dense matrix the sparsification came from is symmetric.
        np.testing.assert_allclose(
            model.dense_similarity_, model.dense_similarity_.T
        )

    def test_sparsification_actually_drops_entries(self) -> None:
        """With k=1 on the generated data, most dense entries are dropped."""
        ratings, _, _ = generate_interactions(**SMALL)
        train, _test = train_test_split(ratings, test_fraction=0.2, seed=7)
        model = ItemKNNRecommender(n_neighbors=1).fit(train)
        dense_nonzero = int((model.dense_similarity_ > 0).sum())
        sparse_nonzero = int((model.similarity_ > 0).sum())
        self.assertLess(sparse_nonzero, dense_nonzero)
        self.assertLessEqual(sparse_nonzero, SMALL["n_items"])


class TestScoring(unittest.TestCase):
    """Scoring behaviour on the hand-built frame."""

    def test_neighbour_loved_unseen_item_scores_high(self) -> None:
        """Item 3 (loved alongside items user 0 loved) scores near 5."""
        model = ItemKNNRecommender(n_neighbors=2).fit(hand_train())
        scores = model.score(0)
        self.assertGreater(scores[3], 4.0)
        self.assertIn(3, model.recommend(0, n=1))

    def test_recommendations_exclude_seen_and_personalize(self) -> None:
        """Lists exclude train items and differ across users."""
        ratings, _, _ = generate_interactions(**SMALL)
        train, _test = train_test_split(ratings, test_fraction=0.2, seed=7)
        model = ItemKNNRecommender(n_neighbors=10).fit(train)
        seen = set(train[train["user"] == 0]["item"])
        self.assertTrue(seen.isdisjoint(model.recommend(0, n=10)))
        lists = {tuple(model.recommend(u, n=10)) for u in range(20)}
        self.assertGreater(len(lists), 1)
        self.assertEqual(model.score(0).shape, (SMALL["n_items"],))
        self.assertTrue(np.isfinite(model.score(0)).all())


class TestFallbackAndValidation(unittest.TestCase):
    """Fallback and constructor validation."""

    def test_unseen_user_gets_popularity_fallback(self) -> None:
        """An unknown user id receives the popularity ordering."""
        train = hand_train()
        model = ItemKNNRecommender(n_neighbors=2).fit(train)
        popularity = PopularityRecommender().fit(train)
        np.testing.assert_allclose(model.score(99), popularity.score(99))

    def test_invalid_neighborhood_rejected(self) -> None:
        """n_neighbors below 1 is rejected at construction."""
        with self.assertRaises(ValueError):
            ItemKNNRecommender(n_neighbors=0)


if __name__ == "__main__":
    unittest.main()
