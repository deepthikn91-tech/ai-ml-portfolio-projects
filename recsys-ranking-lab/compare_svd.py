"""SVD matrix factorization comparison (Day 15).

Week 2 closed with a pinned ceiling: no neighbour configuration
beats popularity on Precision@10 (0.1033), and the closest row
(user-kNN at k = 80, 0.1020) gets there by nearly becoming
popularity. Day 15 opens Week 3 by changing the model class:
truncated SVD factorization reads the same interactions through
latent factors instead of raw neighbour agreement.

This script reuses the Day 3 harness unchanged (same split, same
metrics, same K), so its numbers are directly comparable with every
Week 1-2 snapshot in the README. It reports the SVD model at its
default factor count alongside popularity and the two strongest
Week 2 rows, plus the share of centred-matrix energy the kept
factors retain.

Run ``python compare_svd.py`` for the table on the default dataset.
"""

from __future__ import annotations

from compare_baselines import compare_models, format_table
from config import build_dataset, parse_args
from models import (
    PopularityRecommender,
    SVDRecommender,
    UserKNNRecommender,
)


def svd_models() -> dict:
    """The Day 15 comparison set: reference, best kNN rows, SVD."""
    return {
        "popularity": PopularityRecommender(),
        "user_knn_k80": UserKNNRecommender(n_neighbors=80),
        "user_knn_k20_shrunk": UserKNNRecommender(
            n_neighbors=20, shrinkage=10.0
        ),
        "svd_k20": SVDRecommender(n_factors=20),
    }


def main() -> None:
    """Print SVD vs popularity and the best Week 2 rows, shared split."""
    config = parse_args(description=__doc__)
    print(config.describe())
    _ratings, train, test, _user_prefs, _item_topics = build_dataset(config)
    models = svd_models()
    table = compare_models(models, train, test, k=config.k)
    print(format_table(table, k=config.k))
    svd = models["svd_k20"]
    pop = table.loc["popularity", "precision@k"]
    score = table.loc["svd_k20", "precision@k"]
    cov = table.loc["svd_k20", "coverage@k"]
    verdict = "beats" if score > pop else "does not beat"
    print(
        f"\nReading: SVD (20 factors) P@{config.k} {score:.4f} {verdict} "
        f"popularity {pop:.4f},\nwith coverage {cov:.4f} and "
        f"{svd.explained_variance_ratio():.4f} of centred-matrix energy "
        "retained.\nEither way the number is reported as measured; "
        "Day 16 sweeps the factor count."
    )


if __name__ == "__main__":
    main()
