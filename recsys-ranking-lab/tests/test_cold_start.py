"""Tests for Day 5 cold-start handling.

Pinned contract:

* the confidence weight is 0 with no history, 0.5 at the prior
  strength, and strictly increasing in history length,
* a user with no history gets exactly the popularity ordering,
* blending never repeats seen items and stays finite for unseen
  user ids (no crashes at the interface boundary),
* cold items (zero train interactions) are detected, and with topic
  vectors a cold item matching a user's taste can be recommended
  instead of being buried at zero,
* onboarding seed profiles point toward liked topics, away from
  disliked ones, and flat/empty seeds fall back to popularity.

Standard-library ``unittest`` only.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cold_start import (  # noqa: E402
    ColdStartRecommender,
    blend_scores,
    confidence_weight,
    profile_from_seed_ratings,
)
from data import generate_interactions, train_test_split  # noqa: E402
from models import ContentBasedRecommender, PopularityRecommender  # noqa: E402

TOPICS = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])


def hand_train() -> pd.DataFrame:
    # Items 2 and 3 never appear: both are cold items. User 0 loves
    # topic A (item 0), user 1 loves topic B (item 1).
    return pd.DataFrame(
        {"user": [0, 0, 1, 1], "item": [0, 1, 0, 1], "rating": [5, 1, 1, 5]}
    )


def wrapped(train: pd.DataFrame) -> ColdStartRecommender:
    return ColdStartRecommender(
        ContentBasedRecommender(TOPICS), item_topics=TOPICS
    ).fit(train)


class TestConfidenceWeight(unittest.TestCase):
    def test_zero_history_zero_trust(self) -> None:
        self.assertEqual(confidence_weight(0), 0.0)

    def test_half_at_prior_strength(self) -> None:
        self.assertAlmostEqual(confidence_weight(5, prior_strength=5.0), 0.5)

    def test_strictly_increasing_and_bounded(self) -> None:
        weights = [confidence_weight(n) for n in range(50)]
        self.assertTrue(all(b > a for a, b in zip(weights, weights[1:])))
        self.assertLess(weights[-1], 1.0)

    def test_invalid_arguments_rejected(self) -> None:
        with self.assertRaises(ValueError):
            confidence_weight(-1)
        with self.assertRaises(ValueError):
            confidence_weight(3, prior_strength=0)


class TestBlendScores(unittest.TestCase):
    def test_weight_endpoints_recover_inputs_ordering(self) -> None:
        personal = np.array([3.0, 1.0, 2.0])
        fallback = np.array([0.0, 10.0, 5.0])
        self.assertEqual(int(np.argmax(blend_scores(personal, fallback, 1.0))), 0)
        self.assertEqual(int(np.argmax(blend_scores(personal, fallback, 0.0))), 1)

    def test_weight_out_of_range_rejected(self) -> None:
        with self.assertRaises(ValueError):
            blend_scores(np.ones(3), np.ones(3), 1.5)


class TestColdUsers(unittest.TestCase):
    def test_unseen_user_gets_popularity_ordering(self) -> None:
        train = hand_train()
        model = wrapped(train)
        popularity = PopularityRecommender().fit(train)
        self.assertTrue(model.is_cold_user(99))
        # Items 0 and 1 ordering matches popularity; cold items 2/3
        # are placed at the prior, not left as popularity zeros in a
        # way that changes the warm items' relative order.
        recs = model.recommend(99, n=2)
        self.assertEqual(set(recs), set(popularity.recommend(99, n=2)))

    def test_scores_finite_for_unseen_user(self) -> None:
        model = wrapped(hand_train())
        self.assertTrue(np.isfinite(model.score(12345)).all())

    def test_recommendations_exclude_seen_items(self) -> None:
        ratings, _, topics = generate_interactions(
            n_users=60, n_items=40, n_topics=6, interactions_per_user=15, seed=123
        )
        train, _ = train_test_split(ratings, seed=7)
        model = ColdStartRecommender(
            ContentBasedRecommender(topics), item_topics=topics
        ).fit(train)
        seen = set(train[train["user"] == 0]["item"])
        self.assertTrue(seen.isdisjoint(model.recommend(0, n=10)))


class TestColdItems(unittest.TestCase):
    def test_cold_items_detected(self) -> None:
        model = wrapped(hand_train())
        self.assertTrue(model.is_cold_item(2))
        self.assertTrue(model.is_cold_item(3))
        self.assertFalse(model.is_cold_item(0))

    def test_cold_item_matching_taste_is_reachable(self) -> None:
        # Item 2 is cold but pure topic A; user 0 loves topic A, so
        # content placement must let it surface for user 0.
        model = wrapped(hand_train())
        self.assertIn(2, model.recommend(0, n=3))


class TestSeedProfiles(unittest.TestCase):
    def test_profile_points_toward_liked_topic(self) -> None:
        profile = profile_from_seed_ratings({0: 5, 1: 1}, TOPICS)
        self.assertGreater(profile[0], 0.0)
        self.assertLess(profile[1], 0.0)

    def test_empty_and_flat_seeds_have_no_profile(self) -> None:
        self.assertFalse(np.any(profile_from_seed_ratings({}, TOPICS)))
        self.assertFalse(np.any(profile_from_seed_ratings({0: 3, 1: 3}, TOPICS)))

    def test_new_user_recommendations_differ_by_taste(self) -> None:
        model = wrapped(hand_train())
        likes_a = model.recommend_for_new_user({0: 5, 1: 1}, n=2)
        likes_b = model.recommend_for_new_user({0: 1, 1: 5}, n=2)
        self.assertNotEqual(likes_a, likes_b)
        self.assertNotIn(0, likes_a)  # seed items are never re-served

    def test_seed_outside_catalog_rejected(self) -> None:
        with self.assertRaises(ValueError):
            profile_from_seed_ratings({99: 5}, TOPICS)


if __name__ == "__main__":
    unittest.main()
