"""Tests for Day 18 blend weight tuning on a validation split.

These pin the contract the tuning stage promises:

* the validation split partitions train exactly, is deterministic
  for its seed, and uses a seed distinct from the train/test
  split's,
* the weight grid tiles the simplex exactly (every vector sums to
  1, corners and the equal point included) and rejects steps that
  do not divide 1,
* scoring a weight vector from the cached tensor reproduces the
  harness's own number for the equivalent single model, so the
  fast grid path and the slow model path cannot drift apart,
* on the default split the tuning outcome is pinned to its Day 18
  measured values - including the honest headline: the tuned
  vector wins validation by a margin of a few hits over a
  clustered field, and on the one-shot test measurement it beats
  neither popularity (0.1033) nor Day 17's best preset (0.1037),
  landing at 0.0997. Tuning was done honestly and still did not
  manufacture a win.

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

from compare_baselines import compare_models, evaluate_model  # noqa: E402
from compare_blending import blend_components  # noqa: E402
from config import RunConfig, build_dataset  # noqa: E402
from models import PopularityRecommender  # noqa: E402
from tune_blending import (  # noqa: E402
    GRID_STEP,
    VALIDATION_SEED,
    component_score_tensor,
    evaluate_weights,
    split_validation,
    tune_weights,
    tuned_test_models,
    weight_grid,
)

NAMES = ["popularity", "user_knn", "item_adj", "svd1"]


class TestSplitValidation(unittest.TestCase):
    """The validation carve-out from train."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build the default train frame once for the class."""
        _r, cls.train, cls.test, _p, _t = build_dataset(RunConfig())

    def test_split_partitions_train_exactly(self) -> None:
        """Fit and validation frames are disjoint and cover train."""
        fit, val = split_validation(self.train)
        self.assertEqual(len(fit) + len(val), len(self.train))
        merged = pd.concat([fit, val]).sort_values(
            ["user", "item", "rating"]
        ).reset_index(drop=True)
        original = self.train.sort_values(
            ["user", "item", "rating"]
        ).reset_index(drop=True)
        pd.testing.assert_frame_equal(merged, original)

    def test_split_is_deterministic(self) -> None:
        """The same seed reproduces the same validation frame."""
        _f1, val1 = split_validation(self.train)
        _f2, val2 = split_validation(self.train)
        pd.testing.assert_frame_equal(val1, val2)

    def test_seed_differs_from_test_split_seed(self) -> None:
        """Validation must not reuse the train/test split's seed."""
        self.assertNotEqual(VALIDATION_SEED, RunConfig().split_seed)

    def test_bad_fraction_rejected(self) -> None:
        """A fraction outside (0, 1) fails before any split."""
        with self.assertRaises(ValueError):
            split_validation(self.train, fraction=1.0)


class TestWeightGrid(unittest.TestCase):
    """The simplex grid the search runs over."""

    def test_default_grid_has_35_vectors_summing_to_one(self) -> None:
        """Step 0.25 over 4 components gives C(7, 3) = 35 vectors."""
        grid = weight_grid(NAMES, step=GRID_STEP)
        self.assertEqual(len(grid), 35)
        for weights in grid:
            self.assertAlmostEqual(sum(weights.values()), 1.0)

    def test_grid_includes_corners_and_equal_point(self) -> None:
        """The grid can answer 'one component only' and 'equal'."""
        grid = weight_grid(NAMES, step=GRID_STEP)
        for name in NAMES:
            corner = {n: 1.0 if n == name else 0.0 for n in NAMES}
            self.assertIn(corner, grid)
        self.assertIn({n: 0.25 for n in NAMES}, grid)

    def test_step_that_does_not_divide_one_rejected(self) -> None:
        """Step 0.3 cannot tile the simplex and must fail loudly."""
        with self.assertRaises(ValueError):
            weight_grid(NAMES, step=0.3)

    def test_bad_steps_rejected(self) -> None:
        """Zero, negative and over-1 steps are all invalid."""
        for step in (0.0, -0.25, 1.5):
            with self.subTest(step=step), self.assertRaises(ValueError):
                weight_grid(NAMES, step=step)


class TestEvaluateWeights(unittest.TestCase):
    """The cached-tensor scoring path against the harness path."""

    def test_single_component_matches_harness(self) -> None:
        """Weight 1 on popularity reproduces evaluate_model exactly."""
        _r, train, test, _p, _t = build_dataset(
            RunConfig(n_users=60, n_items=50, interactions_per_user=20)
        )
        pop = PopularityRecommender().fit(train)
        expected = evaluate_model(pop, test, n_items=50, k=10)
        users = sorted(int(u) for u in test["user"].unique())
        tensor = component_score_tensor({"popularity": pop}, users, 50)
        relevant = test.groupby("user")["item"].apply(set).to_dict()
        seen = train.groupby("user")["item"].apply(set).to_dict()
        got = evaluate_weights(
            tensor, np.array([1.0]), relevant, seen, users, 50, k=10
        )
        self.assertAlmostEqual(got["precision@k"], expected["precision@k"])
        self.assertAlmostEqual(got["coverage@k"], expected["coverage@k"])


class TestDefaultSplitTuning(unittest.TestCase):
    """The Day 18 tuning outcome on the default split, pinned."""

    @classmethod
    def setUpClass(cls) -> None:
        """Tune once on the default train frame for the class."""
        config = RunConfig()
        _r, train, test, _p, _t = build_dataset(config)
        cls.best, cls.val_table = tune_weights(train, k=config.k)
        cls.test_table = compare_models(
            tuned_test_models(cls.best), train, test, k=config.k
        )

    def test_table_covers_the_whole_grid(self) -> None:
        """Every grid vector was scored on validation."""
        self.assertEqual(len(self.val_table), 35)

    def test_best_weights_pinned(self) -> None:
        """The validation winner is the Day 18 measured vector."""
        self.assertEqual(
            self.best,
            {"popularity": 0.25, "user_knn": 0.5, "item_adj": 0.0, "svd1": 0.25},
        )
        self.assertAlmostEqual(sum(self.best.values()), 1.0)

    def test_validation_winner_score_pinned(self) -> None:
        """The winner's validation P@10 is 0.0920 at coverage 0.1400."""
        self.assertAlmostEqual(
            float(self.val_table.loc[0, "precision@k"]), 0.0920, places=4
        )
        self.assertAlmostEqual(
            float(self.val_table.loc[0, "coverage@k"]), 0.1400, places=4
        )

    def test_validation_field_is_clustered(self) -> None:
        """The top five validation rows sit within a few hits.

        P@10 over 300 validation users moves in steps of 1/3000,
        so a top-five spread of at most 0.001 (three hits) means
        the winner was never separated from its runners-up - the
        context the test-split result below has to be read with.
        """
        top5 = self.val_table.head(5)["precision@k"]
        self.assertLessEqual(float(top5.max() - top5.min()), 0.001 + 1e-12)

    def test_tuned_blend_test_row_pinned(self) -> None:
        """On test the tuned blend lands at P@10 0.0997, Cov 0.1300."""
        self.assertAlmostEqual(
            float(self.test_table.loc["blend_tuned", "precision@k"]),
            0.0997,
            places=4,
        )
        self.assertAlmostEqual(
            float(self.test_table.loc["blend_tuned", "coverage@k"]),
            0.1300,
            places=4,
        )

    def test_tuning_did_not_beat_popularity_or_best_preset(self) -> None:
        """The honest headline: honest tuning, no manufactured win."""
        tuned = float(self.test_table.loc["blend_tuned", "precision@k"])
        self.assertLess(tuned, float(self.test_table.loc["popularity", "precision@k"]))
        self.assertLess(tuned, float(self.test_table.loc["blend_pop_svd", "precision@k"]))
        self.assertAlmostEqual(
            float(self.test_table.loc["popularity", "precision@k"]), 0.1033, places=4
        )
        self.assertAlmostEqual(
            float(self.test_table.loc["blend_pop_svd", "precision@k"]), 0.1037, places=4
        )


if __name__ == "__main__":
    unittest.main()
