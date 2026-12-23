"""Item-kNN comparison (Day 9).

Day 8's user-based kNN reached P@10 0.0953 - close to popularity's
0.1033 and far above the topic-only ceiling - by reading interaction
patterns between users. Day 9 transposes the neighbourhood: item-based
kNN with plain cosine similarity and top-k similarity sparsification,
scored on the same Day 3 harness (same split, same metrics, same K),
so its numbers are directly comparable with the Day 8 table and every
Week 1 snapshot in the README. User-kNN is included in the table so
the two collaborative axes compare head to head on one split.

Run ``python compare_item_knn.py`` for the table on the default dataset.
"""

from __future__ import annotations

from compare_baselines import compare_models, default_baselines, format_table
from config import build_dataset, parse_args
from models import ItemKNNRecommender, UserKNNRecommender


def main() -> None:
    """Print item-kNN vs user-kNN and baselines on a shared split."""
    config = parse_args(description=__doc__)
    print(config.describe())
    _ratings, train, test, _user_prefs, _item_topics = build_dataset(config)
    models = default_baselines()
    models["user_knn"] = UserKNNRecommender(n_neighbors=20)
    models["item_knn"] = ItemKNNRecommender(n_neighbors=20)
    table = compare_models(models, train, test, k=config.k)
    print(format_table(table, k=config.k))
    pop = table.loc["popularity", "precision@k"]
    user_knn = table.loc["user_knn", "precision@k"]
    item_knn = table.loc["item_knn", "precision@k"]
    cov = table.loc["item_knn", "coverage@k"]
    verdict = "beats" if item_knn > pop else "does not beat"
    print(
        f"\nReading: item-kNN P@{config.k} {item_knn:.4f} {verdict} popularity "
        f"{pop:.4f}\n(user-kNN {user_knn:.4f} on the same split), with coverage "
        f"{cov:.4f}. Either way the number is\nreported as measured; Day 10 "
        "compares similarity variants (Pearson, adjusted cosine)."
    )


if __name__ == "__main__":
    main()
