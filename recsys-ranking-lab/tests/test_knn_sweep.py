"""Tests for the Day 11 neighbourhood-size sweep.

These pin the contract the sweep promises:

* the sweep covers exactly the requested sizes for both kNN models,
  plus one popularity reference row with n_neighbors 0,
* the k=20 rows reproduce the Day 8 / Day 10 snapshot values on the
  default split, so the sweep is measuring the same models,
* ``best_by_model`` picks the highest-precision row per model and
  breaks ties toward the smaller neighbourhood,
* unusable sweeps (one size, duplicates, non-positive sizes) are
  rejected before any model is fitted.

Standard-library ``unittest`` only. Run from the project root:
``python -m unittest discover -s tests -v``
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import RunConfig, build_dataset  # noqa: E402
from sweep_knn import best_by_model, run_sweep, validate_neighborhoods  # noqa: E402

SMALL = dict(n_users=60, n_items=40, n_topics=6, interactions_per_user=15, seed=123)


def small_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A small shared split for the structural sweep tests."""
    from data import generate_interactions, train_test_split

    ratings, _, _ = generate_interactions(**SMALL)
    return train_test_split(ratings, test_fraction=0.2, seed=7)


class TestSweepStructure(unittest.TestCase):
    """Shape and reference-row contract of the sweep table."""

    def test_sweep_covers_both_models_at_each_size(self) -> None:
        """Two rows per size (user + item), sizes in the given order."""
        train, test = small_split()
        table = run_sweep(train, test, neighborhoods=(1, 5, 20), k=10)
        swept = table[table["model"] != "popularity"]
        self.assertEqual(
            sorted(swept["n_neighbors"].unique().tolist()), [1, 5, 20]
        )
        for n in (1, 5, 20):
            models = set(swept[swept["n_neighbors"] == n]["model"])
            self.assertEqual(models, {"user_knn", "item_adjusted"})
        self.assertTrue((swept["precision@k"] >= 0).all())
        self.assertTrue((swept["precision@k"] <= 1).all())

    def test_popularity_reference_row(self) -> None:
        """Exactly one popularity row, marked n_neighbors=0."""
        train, test = small_split()
        table = run_sweep(train, test, neighborhoods=(1, 5), k=10)
        pop = table[table["model"] == "popularity"]
        self.assertEqual(len(pop), 1)
        self.assertEqual(int(pop.iloc[0]["n_neighbors"]), 0)


class TestSnapshotReproduction(unittest.TestCase):
    """The sweep at k=20 must reproduce the earlier days' numbers."""

    def test_default_k20_matches_days_8_and_10(self) -> None:
        """user_knn 0.0953 and item_adjusted 0.0687 on the default split."""
        _r, train, test, _p, _t = build_dataset(RunConfig())
        table = run_sweep(train, test, neighborhoods=(5, 20), k=10)
        at20 = table[table["n_neighbors"] == 20].set_index("model")
        self.assertAlmostEqual(
            float(at20.loc["user_knn", "precision@k"]), 0.0953, places=4
        )
        self.assertAlmostEqual(
            float(at20.loc["item_adjusted", "precision@k"]), 0.0687, places=4
        )
        pop = table[table["model"] == "popularity"].iloc[0]
        self.assertAlmostEqual(float(pop["precision@k"]), 0.1033, places=4)


class TestBestByModel(unittest.TestCase):
    """Best-row selection, including the smaller-k tie break."""

    def test_picks_max_and_breaks_ties_toward_smaller(self) -> None:
        """Hand table: user best is k=10 outright, item ties go to k=5."""
        table = pd.DataFrame(
            {
                "model": [
                    "popularity", "user_knn", "user_knn",
                    "item_adjusted", "item_adjusted",
                ],
                "n_neighbors": [0, 5, 10, 5, 20],
                "precision@k": [0.10, 0.08, 0.09, 0.07, 0.07],
                "recall@k": [0.1] * 5,
                "hit_rate@k": [0.5] * 5,
                "coverage@k": [0.1] * 5,
                "n_users": [300] * 5,
            }
        )
        best = best_by_model(table).set_index("model")
        self.assertNotIn("popularity", best.index)
        self.assertEqual(int(best.loc["user_knn", "n_neighbors"]), 10)
        self.assertEqual(int(best.loc["item_adjusted", "n_neighbors"]), 5)


class TestValidation(unittest.TestCase):
    """Unusable sweep definitions are rejected up front."""

    def test_rejects_single_duplicate_and_nonpositive(self) -> None:
        """One size, a repeated size, and zero each raise ValueError."""
        for bad in ((20,), (5, 5), (0, 5), (-1, 5)):
            with self.assertRaises(ValueError):
                validate_neighborhoods(bad)

    def test_accepts_a_normal_sweep(self) -> None:
        """A distinct positive sweep passes through unchanged."""
        self.assertEqual(validate_neighborhoods((1, 5, 20)), (1, 5, 20))


if __name__ == "__main__":
    unittest.main()
