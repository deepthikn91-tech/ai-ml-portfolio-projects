"""Tests for the Day 8 user-based kNN recommender.

These pin the contract the model promises:

* similar users are each other's top neighbours, dissimilar users
  are not, and a user is never their own neighbour,
* an item loved by a user's close neighbour and unseen by the user
  scores above an item that neighbour disliked,
* recommendations never repeat train items and are personalized,
* neighbour-less / unseen users fall back to popularity,
* an invalid neighbourhood size is rejected at construction,
* similarity is symmetric, zero on the diagonal, and in [0, 1].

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
from models import PopularityRecommender, UserKNNRecommender  # noqa: E402

SMALL = dict(n_users=60, n_items=40, n_topics=6, interactions_per_user=15, seed=123)


def hand_train() -> pd.DataFrame:
    """Users 0 and 1 share taste; user 2 has the opposite taste."""
    return pd.DataFrame(
        {
            "user": [0, 0, 1, 1, 1, 2, 2, 2],
            "item": [0, 1, 0, 1, 3, 0, 1, 3],
            "rating": [5, 1, 5, 1, 5, 1, 5, 1],
        }
    )


class TestNeighbourhoods(unittest.TestCase):
    """Neighbour structure on the hand-built frame."""

    def test_similar_user_is_top_neighbour(self) -> None:
        """User 0's closest neighbour is the like-minded user 1."""
        model = UserKNNRecommender(n_neighbors=2).fit(hand_train())
        self.assertEqual(int(model.neighbours_[0][0]), 1)

    def test_user_is_never_own_neighbour(self) -> None:
        """No user appears in their own neighbour list."""
        model = UserKNNRecommender(n_neighbors=2).fit(hand_train())
        for user in range(model.n_users):
            self.assertNotIn(user, model.neighbours_[user].tolist())

    def test_similarity_properties(self) -> None:
        """Similarity is symmetric, zero-diagonal, and within [0, 1]."""
        model = UserKNNRecommender(n_neighbors=2).fit(hand_train())
        sim = model.similarity_
        np.testing.assert_allclose(sim, sim.T)
        np.testing.assert_allclose(np.diag(sim), 0.0)
        self.assertGreaterEqual(float(sim.min()), 0.0)
        self.assertLessEqual(float(sim.max()), 1.0)


class TestScoring(unittest.TestCase):
    """Scoring behaviour on the hand-built frame."""

    def test_neighbour_loved_unseen_item_scores_high(self) -> None:
        """Item 3 (loved by user 1, unseen by user 0) beats item 2."""
        model = UserKNNRecommender(n_neighbors=2).fit(hand_train())
        scores = model.score(0)
        # Item 2 was seen by nobody, so it sits at user 0's mean;
        # item 3 inherits user 1's above-mean rating for it.
        self.assertGreater(scores[3], scores[2])
        self.assertIn(3, model.recommend(0, n=2))

    def test_recommendations_exclude_seen_and_personalize(self) -> None:
        """Lists exclude train items and differ across users."""
        ratings, _, _ = generate_interactions(**SMALL)
        train, _test = train_test_split(ratings, test_fraction=0.2, seed=7)
        model = UserKNNRecommender(n_neighbors=10).fit(train)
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
        model = UserKNNRecommender(n_neighbors=2).fit(train)
        popularity = PopularityRecommender().fit(train)
        np.testing.assert_allclose(model.score(99), popularity.score(99))

    def test_invalid_neighborhood_rejected(self) -> None:
        """n_neighbors below 1 is rejected at construction."""
        with self.assertRaises(ValueError):
            UserKNNRecommender(n_neighbors=0)


if __name__ == "__main__":
    unittest.main()
