"""Tests for the Day 17 score-blending (linear ranking) stage.

These pin the contract the blending stage promises:

* score normalisation maps a vector to [0, 1] with its max at 1,
  and a constant vector to zeros (no ordering, no contribution),
* weight validation rejects unknown models, negative or
  non-finite weights and all-zero weight sets, and normalises
  the surviving weights to sum to 1,
* a blend weighted entirely on one component reproduces that
  component's recommendations, and equal weights are the default,
* seen items are excluded from a blend's recommendations, as for
  every other model in the project,
* on the default split the reference rows reproduce their own
  days' snapshots (popularity 0.1033, user-kNN shrunk 0.0983,
  item adjusted shrunk 0.0893, SVD-1 0.1033) and every preset
  blend row is pinned to its Day 17 value - including the honest
  headline: the only preset above popularity is pop+svd at
  0.1037, a one-hit margin (1/3000) from blending popularity with
  the component Day 16 showed is popularity rediscovered, and every
  preset carrying a genuinely personalized component at a
  non-trivial weight lands at or below popularity while widening
  coverage.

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

from compare_baselines import compare_models  # noqa: E402
from compare_blending import (  # noqa: E402
    BLEND_PRESETS,
    best_blend,
    blend_components,
    blending_models,
)
from config import RunConfig, build_dataset  # noqa: E402
from models import PopularityRecommender, UserKNNRecommender  # noqa: E402
from ranking import (  # noqa: E402
    BlendedRecommender,
    normalize_scores,
    validate_weights,
)


def hand_frame() -> pd.DataFrame:
    """A tiny ratings frame where popularity and kNN disagree."""
    rows = []
    ratings = {
        0: {0: 5, 1: 5, 2: 1, 3: 1},
        1: {0: 5, 1: 4, 2: 1, 3: 2},
        2: {0: 1, 1: 1, 2: 5, 3: 5},
        3: {0: 1, 1: 2, 2: 5, 3: 4},
    }
    for user, items in ratings.items():
        for item, rating in items.items():
            rows.append((user, item, rating))
    return pd.DataFrame(rows, columns=["user", "item", "rating"])


class TestNormalizeScores(unittest.TestCase):
    """Per-user min-max normalisation."""

    def test_endpoints_map_to_zero_and_one(self) -> None:
        """The minimum scores 0 and the maximum scores 1."""
        out = normalize_scores(np.array([2.0, 4.0, 6.0]))
        np.testing.assert_allclose(out, [0.0, 0.5, 1.0])

    def test_constant_vector_becomes_zeros(self) -> None:
        """A model with no ordering for a user contributes nothing."""
        out = normalize_scores(np.array([3.0, 3.0, 3.0]))
        np.testing.assert_allclose(out, [0.0, 0.0, 0.0])

    def test_non_finite_entries_score_zero(self) -> None:
        """An unscored (inf) item cannot win a blend by magnitude."""
        out = normalize_scores(np.array([1.0, np.inf, 3.0]))
        self.assertEqual(float(out[1]), 0.0)
        self.assertEqual(float(out[2]), 1.0)


class TestValidateWeights(unittest.TestCase):
    """Blend-weight validation and normalisation."""

    def test_weights_normalise_to_sum_one(self) -> None:
        """Raw weights are rescaled, preserving their ratios."""
        out = validate_weights(
            {"popularity": 3.0, "user_knn": 1.0},
            ["popularity", "user_knn"],
        )
        self.assertAlmostEqual(out["popularity"], 0.75)
        self.assertAlmostEqual(sum(out.values()), 1.0)

    def test_missing_model_gets_zero_weight(self) -> None:
        """A component absent from the weights is switched off."""
        out = validate_weights({"a": 1.0}, ["a", "b"])
        self.assertEqual(out["b"], 0.0)

    def test_unknown_model_rejected(self) -> None:
        """A weight for a model that is not a component is an error."""
        with self.assertRaises(ValueError):
            validate_weights({"nope": 1.0}, ["a"])

    def test_negative_weight_rejected(self) -> None:
        """Negative weights would invert a model's ranking."""
        with self.assertRaises(ValueError):
            validate_weights({"a": -0.5, "b": 1.0}, ["a", "b"])

    def test_all_zero_weights_rejected(self) -> None:
        """An all-zero blend ranks nothing and must fail loudly."""
        with self.assertRaises(ValueError):
            validate_weights({"a": 0.0}, ["a"])

    def test_empty_component_set_rejected(self) -> None:
        """A blend of no models is a caller bug."""
        with self.assertRaises(ValueError):
            validate_weights({}, [])
        with self.assertRaises(ValueError):
            BlendedRecommender({})


class TestBlendedRecommender(unittest.TestCase):
    """The blended model on a hand frame."""

    def setUp(self) -> None:
        """Fit single-component blends for the equivalence checks."""
        self.train = hand_frame()

    def test_single_component_blend_matches_component(self) -> None:
        """Weight 1 on popularity reproduces popularity's list."""
        pop = PopularityRecommender().fit(self.train)
        blend = BlendedRecommender(
            {"popularity": PopularityRecommender()},
            weights={"popularity": 1.0},
        ).fit(self.train)
        for user in range(4):
            self.assertEqual(blend.recommend(user, n=2), pop.recommend(user, n=2))

    def test_default_weights_are_equal(self) -> None:
        """Omitting weights blends every component equally."""
        blend = BlendedRecommender(blend_components())
        self.assertTrue(
            all(abs(w - 0.25) < 1e-12 for w in blend.weights_.values())
        )

    def test_recommendations_exclude_seen_items(self) -> None:
        """The base-class seen exclusion holds for blends too."""
        rows = [
            (0, 0, 5), (0, 1, 4),
            (1, 0, 5), (1, 1, 4), (1, 2, 1), (1, 3, 1),
            (2, 0, 1), (2, 1, 1), (2, 2, 5), (2, 3, 5),
            (3, 0, 1), (3, 1, 2), (3, 2, 5), (3, 3, 4),
        ]
        frame = pd.DataFrame(rows, columns=["user", "item", "rating"])
        blend = BlendedRecommender(blend_components()).fit(frame)
        for item in blend.recommend(0, n=2):
            self.assertNotIn(item, {0, 1})

    def test_score_shape_and_range(self) -> None:
        """Blended scores cover the catalog and lie in [0, 1]."""
        blend = BlendedRecommender(blend_components()).fit(self.train)
        scores = blend.score(0)
        self.assertEqual(scores.shape, (blend.n_items,))
        self.assertTrue((scores >= 0.0).all())
        self.assertTrue((scores <= 1.0 + 1e-12).all())


class TestDefaultSplitBlending(unittest.TestCase):
    """The Day 17 preset table on the default split, pinned."""

    @classmethod
    def setUpClass(cls) -> None:
        """Run the full blending comparison once for the class."""
        config = RunConfig()
        _r, train, test, _p, _t = build_dataset(config)
        cls.table = compare_models(blending_models(), train, test, k=config.k)

    def test_reference_rows_reproduce_their_days(self) -> None:
        """Each component alone reproduces its own day's snapshot."""
        expected = {
            "popularity": 0.1033,
            "user_knn": 0.0983,
            "item_adj": 0.0893,
            "svd1": 0.1033,
        }
        for name, p_at_10 in expected.items():
            with self.subTest(model=name):
                self.assertAlmostEqual(
                    float(self.table.loc[name, "precision@k"]), p_at_10, places=4
                )

    def test_preset_rows_pinned(self) -> None:
        """Every preset blend is pinned to its Day 17 measured value."""
        expected = {
            "blend_pop_user": (0.1007, 0.1250),
            "blend_pop_item": (0.1030, 0.1550),
            "blend_pop_svd": (0.1037, 0.1000),
            "blend_personal_only": (0.0987, 0.4650),
            "blend_equal_all": (0.1017, 0.1400),
            "blend_pop_heavy": (0.1020, 0.1100),
        }
        self.assertEqual(set(BLEND_PRESETS), set(expected))
        for name, (p_at_10, cov) in expected.items():
            with self.subTest(blend=name):
                self.assertAlmostEqual(
                    float(self.table.loc[name, "precision@k"]), p_at_10, places=4
                )
                self.assertAlmostEqual(
                    float(self.table.loc[name, "coverage@k"]), cov, places=4
                )

    def test_best_blend_is_pop_svd_by_one_hit(self) -> None:
        """The winning preset is pop+svd, one hit above popularity."""
        self.assertEqual(best_blend(self.table), "blend_pop_svd")
        margin = float(
            self.table.loc["blend_pop_svd", "precision@k"]
            - self.table.loc["popularity", "precision@k"]
        )
        # One extra hit in 300 users x 10 slots is exactly 1/3000.
        self.assertAlmostEqual(margin, 1.0 / 3000.0, places=6)

    def test_personal_only_beats_its_ingredients(self) -> None:
        """user+item with no popularity beats both ingredients alone."""
        personal = float(self.table.loc["blend_personal_only", "precision@k"])
        self.assertGreater(
            personal, float(self.table.loc["user_knn", "precision@k"])
        )
        self.assertGreater(
            personal, float(self.table.loc["item_adj", "precision@k"])
        )
        self.assertLess(
            personal, float(self.table.loc["popularity", "precision@k"])
        )

    def test_best_blend_rejects_component_only_table(self) -> None:
        """A table with no blend rows has no best blend."""
        with self.assertRaises(ValueError):
            best_blend(self.table.loc[["popularity", "user_knn"]])


if __name__ == "__main__":
    unittest.main()
