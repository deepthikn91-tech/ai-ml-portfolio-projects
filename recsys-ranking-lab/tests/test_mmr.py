"""Tests for Day 19 MMR diversification re-ranking.

These pin the contract the diversification stage promises:

* topic similarity is a true cosine matrix (unit diagonal for
  non-degenerate items, symmetric, zero-vector items similar to
  nothing), and bad topic matrices are rejected,
* the greedy MMR selection is hand-verifiable: with three items
  where two are near-duplicates, a mid lambda picks the
  near-duplicate's diverse rival second while lambda 1 keeps
  pure relevance order; masked (-inf) items are never selected,
* ``lambda_ = 1`` is an exact control: an MMR wrapper at lambda
  1 reproduces its base model's recommendations list for list,
* intra-list diversity is 0 for lists under two items and for
  identical-topic lists, and 1 for orthogonal items,
* on the default split the Day 19 outcome is pinned to its
  measured values - including the honest headline: MMR buys
  real diversity and coverage (blend ILD 0.4601 -> 0.5686 and
  coverage 0.1400 -> 0.3550 at lambda 0.5) and pays real
  precision for it (P@10 0.1017 -> 0.0953), and at lambda 0 it
  pays much more (0.0650) for a little more diversity (0.6354).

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

from compare_mmr import compare_mmr  # noqa: E402
from config import RunConfig, build_dataset  # noqa: E402
from diversify import (  # noqa: E402
    MMRReranker,
    evaluate_diversity,
    intra_list_diversity,
    mmr_select,
    topic_similarity,
    validate_lambda,
)
from models import PopularityRecommender  # noqa: E402


def hand_topics() -> np.ndarray:
    """Three items: 0 and 1 near-duplicates, 2 orthogonal to both."""
    return np.array(
        [
            [1.0, 0.0],
            [0.99, 0.01],
            [0.0, 1.0],
        ]
    )


class TestValidateLambda(unittest.TestCase):
    """The trade-off weight's range."""

    def test_endpoints_and_middle_accepted(self) -> None:
        """0, 0.5 and 1 are all valid trade-off weights."""
        for value in (0.0, 0.5, 1.0):
            self.assertEqual(validate_lambda(value), value)

    def test_out_of_range_rejected(self) -> None:
        """Weights outside [0, 1] are not trade-offs and fail."""
        for value in (-0.1, 1.1, float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_lambda(value)


class TestTopicSimilarity(unittest.TestCase):
    """The cosine matrix over item topic vectors."""

    def test_hand_matrix(self) -> None:
        """Near-duplicates score ~1, orthogonal items score 0."""
        sim = topic_similarity(hand_topics())
        self.assertAlmostEqual(float(sim[0, 0]), 1.0)
        self.assertAlmostEqual(float(sim[0, 2]), 0.0)
        self.assertGreater(float(sim[0, 1]), 0.99)
        self.assertAlmostEqual(float(sim[1, 0]), float(sim[0, 1]))

    def test_zero_vector_item_is_similar_to_nothing(self) -> None:
        """An item with no topic mass gets 0 similarity everywhere."""
        topics = np.array([[1.0, 0.0], [0.0, 0.0]])
        sim = topic_similarity(topics)
        self.assertEqual(float(sim[1, 1]), 0.0)
        self.assertEqual(float(sim[0, 1]), 0.0)

    def test_bad_topics_rejected(self) -> None:
        """Non-2-D and non-finite topic matrices fail loudly."""
        with self.assertRaises(ValueError):
            topic_similarity(np.array([1.0, 2.0]))
        with self.assertRaises(ValueError):
            topic_similarity(np.array([[np.inf, 0.0]]))


class TestMMRSelect(unittest.TestCase):
    """The greedy selection, verified by hand."""

    def test_lambda_one_is_pure_relevance_order(self) -> None:
        """At lambda 1 the selection is relevance descending."""
        sim = topic_similarity(hand_topics())
        got = mmr_select(np.array([0.9, 0.8, 0.7]), sim, 3, lambda_=1.0)
        self.assertEqual(got, [0, 1, 2])

    def test_mid_lambda_diversifies_the_second_pick(self) -> None:
        """At lambda 0.5 the orthogonal item beats the near-duplicate.

        After picking item 0, item 1's MMR score is
        0.5*0.8 - 0.5*~1.0 < 0 while item 2's is 0.5*0.7 - 0 = 0.35,
        so the diverse item goes second even though its relevance
        is lower - the exact behaviour MMR exists to produce.
        """
        sim = topic_similarity(hand_topics())
        got = mmr_select(np.array([0.9, 0.8, 0.7]), sim, 3, lambda_=0.5)
        self.assertEqual(got, [0, 2, 1])

    def test_masked_items_are_never_selected(self) -> None:
        """-inf relevance (seen items) stays out at any lambda."""
        sim = topic_similarity(hand_topics())
        got = mmr_select(np.array([0.9, -np.inf, 0.7]), sim, 3, lambda_=0.5)
        self.assertEqual(got, [0, 2])

    def test_bad_inputs_rejected(self) -> None:
        """n < 1 and a mismatched similarity shape fail loudly."""
        sim = topic_similarity(hand_topics())
        with self.assertRaises(ValueError):
            mmr_select(np.array([0.9, 0.8, 0.7]), sim, 0)
        with self.assertRaises(ValueError):
            mmr_select(np.array([0.9, 0.8]), sim, 2)


class TestIntraListDiversity(unittest.TestCase):
    """The ILD metric's edge cases and hand values."""

    def test_short_lists_have_zero_diversity(self) -> None:
        """Zero- and one-item lists have no pairs, defined as 0."""
        sim = topic_similarity(hand_topics())
        self.assertEqual(intra_list_diversity([], sim), 0.0)
        self.assertEqual(intra_list_diversity([0], sim), 0.0)

    def test_orthogonal_pair_is_fully_diverse(self) -> None:
        """Two orthogonal items give ILD exactly 1."""
        sim = topic_similarity(hand_topics())
        self.assertAlmostEqual(intra_list_diversity([0, 2], sim), 1.0)

    def test_near_duplicate_pair_is_barely_diverse(self) -> None:
        """Two near-duplicate items give ILD near 0."""
        sim = topic_similarity(hand_topics())
        self.assertLess(intra_list_diversity([0, 1], sim), 0.01)


class TestMMRWrapper(unittest.TestCase):
    """The wrapper's control property and seen-item exclusion."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build a small dataset once for the wrapper tests."""
        config = RunConfig(
            n_users=60, n_items=50, interactions_per_user=20
        )
        _r, cls.train, cls.test, _p, cls.topics = build_dataset(config)

    def test_lambda_one_reproduces_base_recommendations(self) -> None:
        """The control: lambda 1 returns the base lists unchanged."""
        base = PopularityRecommender().fit(self.train)
        wrapped = MMRReranker(
            PopularityRecommender(), self.topics, lambda_=1.0,
            candidate_pool=50,
        ).fit(self.train)
        for user in (0, 7, 42):
            self.assertEqual(wrapped.recommend(user, n=10), base.recommend(user, n=10))

    def test_recommendations_exclude_seen_and_have_requested_length(self) -> None:
        """MMR lists are full-length and never re-serve train items."""
        wrapped = MMRReranker(
            PopularityRecommender(), self.topics, lambda_=0.5,
            candidate_pool=50,
        ).fit(self.train)
        seen = self.train.groupby("user")["item"].apply(set).to_dict()
        for user in (0, 7, 42):
            recs = wrapped.recommend(user, n=10)
            self.assertEqual(len(recs), 10)
            self.assertTrue(set(recs).isdisjoint(seen[user]))

    def test_bad_candidate_pool_rejected(self) -> None:
        """A pool under 1 item cannot feed a list and fails."""
        with self.assertRaises(ValueError):
            MMRReranker(
                PopularityRecommender(), self.topics, candidate_pool=0
            )

    def test_score_is_the_base_models_score(self) -> None:
        """MMR is a list rule, not a score: score() passes through."""
        base = PopularityRecommender().fit(self.train)
        wrapped = MMRReranker(
            PopularityRecommender(), self.topics, lambda_=0.5
        ).fit(self.train)
        np.testing.assert_allclose(wrapped.score(3), base.score(3))


class TestDefaultSplitMMR(unittest.TestCase):
    """The Day 19 MMR outcome on the default split, pinned."""

    @classmethod
    def setUpClass(cls) -> None:
        """Run the Day 19 comparison once on the default split."""
        config = RunConfig()
        _r, train, test, _p, topics = build_dataset(config)
        cls.table = compare_mmr(train, test, topics, k=config.k)

    def test_lambda_one_rows_match_their_bases_exactly(self) -> None:
        """Both controls reproduce their base rows digit for digit."""
        for mmr_row, base_row in (
            ("mmr_blend_l1p0", "blend_equal_all"),
            ("mmr_pop_l1p0", "popularity"),
        ):
            for column in ("precision@k", "recall@k", "coverage@k", "ild@k"):
                self.assertAlmostEqual(
                    float(self.table.loc[mmr_row, column]),
                    float(self.table.loc[base_row, column]),
                    places=4,
                )

    def test_blend_lambda_half_row_pinned(self) -> None:
        """Blend at lambda 0.5: P@10 0.0953, ILD 0.5686, Cov 0.3550."""
        row = self.table.loc["mmr_blend_l0p5"]
        self.assertAlmostEqual(float(row["precision@k"]), 0.0953, places=4)
        self.assertAlmostEqual(float(row["ild@k"]), 0.5686, places=4)
        self.assertAlmostEqual(float(row["coverage@k"]), 0.3550, places=4)

    def test_diversity_and_coverage_rise_as_lambda_falls(self) -> None:
        """ILD and coverage increase monotonically down the sweep."""
        rows = ["mmr_blend_l1p0", "mmr_blend_l0p7", "mmr_blend_l0p5",
                "mmr_blend_l0p3", "mmr_blend_l0p0"]
        ilds = [float(self.table.loc[r, "ild@k"]) for r in rows]
        covs = [float(self.table.loc[r, "coverage@k"]) for r in rows]
        self.assertEqual(ilds, sorted(ilds))
        self.assertEqual(covs, sorted(covs))

    def test_precision_falls_as_lambda_falls(self) -> None:
        """The price is monotone too: every step down costs P@10."""
        rows = ["mmr_blend_l1p0", "mmr_blend_l0p7", "mmr_blend_l0p5",
                "mmr_blend_l0p3", "mmr_blend_l0p0"]
        precisions = [float(self.table.loc[r, "precision@k"]) for r in rows]
        self.assertEqual(precisions, sorted(precisions, reverse=True))

    def test_honest_headline(self) -> None:
        """Diversification is a trade here, never a free win."""
        blend = float(self.table.loc["blend_equal_all", "precision@k"])
        self.assertAlmostEqual(blend, 0.1017, places=4)
        for row in ("mmr_blend_l0p7", "mmr_blend_l0p5", "mmr_blend_l0p3"):
            mmr = self.table.loc[row]
            self.assertLess(float(mmr["precision@k"]), blend)
            self.assertGreater(
                float(mmr["ild@k"]),
                float(self.table.loc["blend_equal_all", "ild@k"]),
            )
        self.assertAlmostEqual(
            float(self.table.loc["mmr_blend_l0p0", "precision@k"]),
            0.0650,
            places=4,
        )


if __name__ == "__main__":
    unittest.main()
