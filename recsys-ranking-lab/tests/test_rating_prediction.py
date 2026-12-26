"""Tests for Day 12 rating prediction (RMSE/MAE alongside ranking).

These pin the contract the module promises:

* ``rmse`` / ``mae`` match hand-computed values, RMSE >= MAE always,
  and both reject an empty error array,
* the mean baselines predict exactly their hand-computed means and
  fall back to the global mean for unseen users / items,
* the bias predictor recovers an exactly additive hand-built frame
  (global + user bias + item bias) with zero error,
* the score-model adapter clips to [1, 5] and reads the wrapped
  model's scores,
* evaluation on a real split is finite for every default predictor,
  covers every test row, and the combined table's kNN rows reproduce
  the Day 8 / Day 10 ranking snapshot values.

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

from config import RunConfig, build_dataset  # noqa: E402
from models import UserKNNRecommender  # noqa: E402
from rating_prediction import (  # noqa: E402
    BiasPredictor,
    GlobalMeanPredictor,
    ItemMeanPredictor,
    ScoreModelPredictor,
    UserMeanPredictor,
    clip_rating,
    compare_predictors,
    default_predictors,
    evaluate_predictor,
    mae,
    rating_and_ranking,
    rmse,
)

HAND = pd.DataFrame(
    {
        "user": [0, 0, 1, 1],
        "item": [0, 1, 0, 1],
        "rating": [5.0, 3.0, 2.0, 4.0],
    }
)


class TestErrorMetrics(unittest.TestCase):
    """Hand-computed RMSE/MAE and their basic properties."""

    def test_hand_values(self) -> None:
        """Errors [0, 2, -1]: RMSE sqrt(5/3), MAE 1.0."""
        errors = np.array([0.0, 2.0, -1.0])
        self.assertAlmostEqual(rmse(errors), float(np.sqrt(5.0 / 3.0)))
        self.assertAlmostEqual(mae(errors), 1.0)

    def test_rmse_at_least_mae(self) -> None:
        """Squaring weights large errors, so RMSE >= MAE on any input."""
        rng = np.random.default_rng(0)
        errors = rng.normal(size=200)
        self.assertGreaterEqual(rmse(errors), mae(errors))

    def test_empty_errors_rejected(self) -> None:
        """No predictions is an error, not a zero."""
        with self.assertRaises(ValueError):
            rmse(np.array([]))
        with self.assertRaises(ValueError):
            mae(np.array([]))

    def test_clip_rating(self) -> None:
        """Predictions are clipped onto the 1-5 scale, inside untouched."""
        self.assertEqual(clip_rating(7.5), 5.0)
        self.assertEqual(clip_rating(-2.0), 1.0)
        self.assertEqual(clip_rating(3.25), 3.25)


class TestMeanBaselines(unittest.TestCase):
    """The three mean floors on the hand frame (global mean 3.5)."""

    def test_global_mean(self) -> None:
        """Every prediction is 3.5, the mean of 5, 3, 2, 4."""
        predictor = GlobalMeanPredictor().fit(HAND)
        self.assertAlmostEqual(predictor.predict(0, 0), 3.5)
        self.assertAlmostEqual(predictor.predict(99, 99), 3.5)

    def test_user_mean_and_unseen_fallback(self) -> None:
        """User 0 means 4.0, user 1 means 3.0, unseen user gets 3.5."""
        predictor = UserMeanPredictor().fit(HAND)
        self.assertAlmostEqual(predictor.predict(0, 1), 4.0)
        self.assertAlmostEqual(predictor.predict(1, 0), 3.0)
        self.assertAlmostEqual(predictor.predict(99, 0), 3.5)

    def test_item_mean_and_unseen_fallback(self) -> None:
        """Item 0 means 3.5, item 1 means 3.5, unseen item gets 3.5."""
        predictor = ItemMeanPredictor().fit(HAND)
        self.assertAlmostEqual(predictor.predict(0, 0), 3.5)
        self.assertAlmostEqual(predictor.predict(0, 1), 3.5)
        self.assertAlmostEqual(predictor.predict(0, 99), 3.5)

    def test_empty_train_rejected(self) -> None:
        """Fitting any mean baseline on no rows raises ValueError."""
        empty = HAND.iloc[0:0]
        for cls in (GlobalMeanPredictor, UserMeanPredictor, ItemMeanPredictor, BiasPredictor):
            with self.assertRaises(ValueError):
                cls().fit(empty)


class TestBiasPredictor(unittest.TestCase):
    """The bias predictor on an exactly additive frame."""

    def test_recovers_additive_frame(self) -> None:
        """rating = 3 + user_bias + item_bias is recovered exactly."""
        # global 3.0; user biases +1 / -1; item biases +0.5 / -0.5
        frame = pd.DataFrame(
            {
                "user": [0, 0, 1, 1],
                "item": [0, 1, 0, 1],
                "rating": [4.5, 3.5, 2.5, 1.5],
            }
        )
        predictor = BiasPredictor().fit(frame)
        result = evaluate_predictor(predictor, frame)
        self.assertAlmostEqual(result["rmse"], 0.0)
        self.assertAlmostEqual(result["mae"], 0.0)
        self.assertAlmostEqual(result["bias"], 0.0)

    def test_unseen_pair_gets_global_mean(self) -> None:
        """Unknown user and item contribute zero bias each."""
        predictor = BiasPredictor().fit(HAND)
        self.assertAlmostEqual(predictor.predict(99, 99), 3.5)


class TestScoreModelAdapter(unittest.TestCase):
    """The adapter over a rating-scale ranking model."""

    def test_predictions_match_clipped_scores(self) -> None:
        """predict(u, i) equals clip(score(u)[i]) for the wrapped model."""
        ratings, _, _ = __import__("data").generate_interactions(
            n_users=40, n_items=30, n_topics=6,
            interactions_per_user=12, seed=5,
        )
        train, _test = __import__("data").train_test_split(ratings, seed=7)
        predictor = ScoreModelPredictor(UserKNNRecommender(n_neighbors=5)).fit(train)
        user, item = int(train.iloc[0]["user"]), int(train.iloc[0]["item"])
        expected = clip_rating(float(predictor.model.score(user)[item]))
        self.assertAlmostEqual(predictor.predict(user, item), expected)
        self.assertTrue(1.0 <= predictor.predict(user, item) <= 5.0)


class TestEvaluationOnSplit(unittest.TestCase):
    """Every default predictor evaluates finitely on a real split."""

    def test_all_predictors_finite_and_complete(self) -> None:
        """RMSE >= MAE >= 0, bias finite, n equals the test size."""
        _r, train, test, _p, _t = build_dataset(RunConfig())
        table = compare_predictors(default_predictors(), train, test)
        self.assertEqual(set(table.index), set(default_predictors()))
        for _name, row in table.iterrows():
            self.assertTrue(np.isfinite(row["rmse"]))
            self.assertGreaterEqual(row["rmse"], row["mae"])
            self.assertGreaterEqual(row["mae"], 0.0)
            self.assertEqual(int(row["n_predictions"]), len(test))

    def test_empty_test_rejected(self) -> None:
        """Evaluating on an empty test frame raises ValueError."""
        predictor = GlobalMeanPredictor().fit(HAND)
        with self.assertRaises(ValueError):
            evaluate_predictor(predictor, HAND.iloc[0:0])

    def test_combined_table_reproduces_ranking_snapshots(self) -> None:
        """kNN rows carry Day 8 / Day 10 P@10; mean rows carry none."""
        _r, train, test, _p, _t = build_dataset(RunConfig())
        table = rating_and_ranking(train, test, k=10)
        self.assertAlmostEqual(
            float(table.loc["user_knn", "precision@k"]), 0.0953, places=4
        )
        self.assertAlmostEqual(
            float(table.loc["item_adjusted", "precision@k"]), 0.0687, places=4
        )
        self.assertAlmostEqual(
            float(table.loc["popularity (ranking only)", "precision@k"]),
            0.1033,
            places=4,
        )
        self.assertTrue(pd.isna(table.loc["global_mean", "precision@k"]))
        self.assertTrue(pd.isna(table.loc["popularity (ranking only)", "rmse"]))


if __name__ == "__main__":
    unittest.main()
