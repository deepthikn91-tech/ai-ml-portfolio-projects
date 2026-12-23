"""User-kNN comparison (Day 8).

Week 1 closed with a precise open problem: no model beat popularity
on Precision@10 (0.1033), and Day 4's oracle probe showed the topic
signal itself cannot clear that bar. Day 8 is the first test of the
other signal source - the interaction patterns themselves - via
user-based kNN collaborative filtering with cosine similarity.

This script reuses the Day 3 harness unchanged (same split, same
metrics, same K), so its numbers are directly comparable with every
Week 1 snapshot in the README.

Run ``python compare_knn.py`` for the table on the default dataset.
"""

from __future__ import annotations

from compare_baselines import compare_models, default_baselines, format_table
from config import build_dataset, parse_args
from models import UserKNNRecommender


def main() -> None:
    """Print user-kNN vs baselines on a shared split."""
    config = parse_args(description=__doc__)
    print(config.describe())
    _ratings, train, test, _user_prefs, _item_topics = build_dataset(config)
    models = default_baselines()
    models["user_knn"] = UserKNNRecommender(n_neighbors=20)
    table = compare_models(models, train, test, k=config.k)
    print(format_table(table, k=config.k))
    pop = table.loc["popularity", "precision@k"]
    knn = table.loc["user_knn", "precision@k"]
    cov = table.loc["user_knn", "coverage@k"]
    verdict = "beats" if knn > pop else "does not beat"
    print(
        f"\nReading: user-kNN P@{config.k} {knn:.4f} {verdict} popularity "
        f"{pop:.4f},\nwith coverage {cov:.4f}. Either way the number is "
        "reported as measured;\nDay 9 adds item-based kNN and Day 11 "
        "sweeps the neighbourhood size."
    )


if __name__ == "__main__":
    main()
