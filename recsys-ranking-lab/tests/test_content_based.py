"""Tests for the Day 4 content-based recommender.

These pin the contract the model promises:

* the user profile is the mean-centred, rating-weighted sum of the
  topic vectors of the items the user rated, L2-normalised,
* a user who loved one topic is recommended unseen items from that
  topic ahead of items from a topic they rated low,
* recommendations never repeat a user's train items and differ
  between users with different tastes (it is actually personalized),
* profile-less users (unseen, or ratings that cancel out) fall back
  to the popularity ordering instead of crashing or returning zeros,
* malformed topic matrices are rejected at construction / fit time,
* on the default dataset the model shows the documented Day 4
  finding: Precision@10 below the popularity reference but catalog
  coverage far above it, with even the true-preference oracle below
  popularity - the claim the README snapshot reports.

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

from compare_baselines import compare_models, default_baselines  # noqa: E402
from data import generate_interactions, train_test_split  # noqa: E402
from models import ContentBasedRecommender, PopularityRecommender  # noqa: E402

SMALL = dict(n_users=60, n_items=40, n_topics=6, interactions_per_user=15, seed=123)

# Three items, two topics: item 0 is pure topic A, item 1 pure topic B,
# item 2 is pure topic A again (unseen by user 0 in the hand-built frame).
TOPICS = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])


def hand_train() -> pd.DataFrame:
    # User 0 loves item 0 (topic A, rating 5) and dislikes item 1
    # (topic B, rating 1); user 1 has the opposite taste.
    return pd.DataFrame(
        {
            "user": [0, 0, 1, 1],
            "item": [0, 1, 0, 1],
            "rating": [5, 1, 1, 5],
        }
    )


class TestProfileConstruction(unittest.TestCase):
    def test_profile_points_toward_loved_topic(self) -> None:
        model = ContentBasedRecommender(TOPICS).fit(hand_train())
        profile = model.profiles_[0]
        self.assertGreater(profile[0], 0.0)
        self.assertLess(profile[1], 0.0)
        self.assertAlmostEqual(np.linalg.norm(profile), 1.0)

    def test_opposite_tastes_give_opposite_profiles(self) -> None:
        model = ContentBasedRecommender(TOPICS).fit(hand_train())
        self.assertLess(float(model.profiles_[0] @ model.profiles_[1]), 0.0)

    def test_unseen_topic_a_item_scores_highest(self) -> None:
        model = ContentBasedRecommender(TOPICS).fit(hand_train())
        scores = model.score(0)
        self.assertGreater(scores[2], scores[1])
        # The only unseen item for user 0 is item 2, so it tops the list.
        self.assertEqual(model.recommend(0, n=1), [2])


class TestRecommendations(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ratings, _, cls.topics = generate_interactions(**SMALL)
        cls.train, cls.test = train_test_split(ratings, test_fraction=0.2, seed=7)
        cls.model = ContentBasedRecommender(cls.topics).fit(cls.train)

    def test_recommendations_exclude_seen_items(self) -> None:
        seen = set(self.train[self.train["user"] == 0]["item"])
        self.assertTrue(seen.isdisjoint(self.model.recommend(0, n=10)))

    def test_recommendations_are_personalized(self) -> None:
        lists = {tuple(self.model.recommend(u, n=10)) for u in range(20)}
        self.assertGreater(len(lists), 1)

    def test_scores_cover_every_item(self) -> None:
        self.assertEqual(self.model.score(0).shape, (SMALL["n_items"],))
        self.assertTrue(np.isfinite(self.model.score(0)).all())


class TestFallbackAndValidation(unittest.TestCase):
    def test_unseen_user_gets_popularity_fallback(self) -> None:
        train = hand_train()
        model = ContentBasedRecommender(TOPICS).fit(train)
        popularity = PopularityRecommender().fit(train)
        # The content model's catalog is wider (item 2 has a topic
        # vector but no interactions, so its popularity score is 0);
        # on the items both models know, the fallback is popularity.
        np.testing.assert_allclose(model.score(99)[:2], popularity.score(99))
        self.assertEqual(model.score(99)[2], 0.0)

    def test_flat_ratings_give_no_profile_and_fall_back(self) -> None:
        # All ratings equal -> centred weights are all zero -> no profile.
        train = pd.DataFrame(
            {"user": [0, 0], "item": [0, 1], "rating": [3, 3]}
        )
        model = ContentBasedRecommender(TOPICS).fit(train)
        self.assertFalse(bool(model.has_profile_[0]))
        popularity = PopularityRecommender().fit(train)
        np.testing.assert_allclose(model.score(0)[:2], popularity.score(0))

    def test_non_2d_topics_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ContentBasedRecommender(np.array([0.5, 0.5]))

    def test_non_finite_topics_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ContentBasedRecommender(np.array([[np.nan, 0.0]]))

    def test_topics_must_cover_every_train_item(self) -> None:
        with self.assertRaises(ValueError):
            ContentBasedRecommender(TOPICS[:1]).fit(hand_train())

    def test_catalog_can_exceed_train_items(self) -> None:
        # Item 2 never appears in train but has a topic vector, so it
        # stays in the catalog and can be recommended (see TOPICS).
        model = ContentBasedRecommender(TOPICS).fit(hand_train())
        self.assertEqual(model.n_items, 3)
        self.assertEqual(model.score(0).shape, (3,))


class TestDefaultDatasetClaim(unittest.TestCase):
    def test_documented_day4_finding(self) -> None:
        # Day 4's honest result: topic-only ranking personalizes
        # (coverage far above popularity) but does not beat the
        # popularity reference on Precision@10, and the ceiling probe
        # shows why - even the generator's true preference vectors
        # score below popularity, because held-out interactions carry
        # a popularity bias the topics cannot see.
        from compare_content import OraclePrefsRecommender

        ratings, prefs, topics = generate_interactions()
        train, test = train_test_split(ratings)
        models = default_baselines()
        models["content_based"] = ContentBasedRecommender(topics)
        models["oracle_prefs"] = OraclePrefsRecommender(prefs, topics)
        table = compare_models(models, train, test, k=10)
        self.assertLess(
            table.loc["content_based", "precision@k"],
            table.loc["popularity", "precision@k"],
        )
        self.assertLess(
            table.loc["oracle_prefs", "precision@k"],
            table.loc["popularity", "precision@k"],
        )
        self.assertGreater(
            table.loc["content_based", "coverage@k"],
            table.loc["popularity", "coverage@k"],
        )


if __name__ == "__main__":
    unittest.main()
