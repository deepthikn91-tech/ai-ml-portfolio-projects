"""Day 1 end-to-end run: synthetic data -> popularity baseline -> smoke check.

Usage:
    python main.py [--users 300] [--items 200] [--seed 42] [--k 10]

    All scripts share the Day 6 flags defined in ``config.py``.

Generates the synthetic interaction dataset, splits it into train/test,
fits the popularity baseline, prints a few sample recommendation lists,
and reports a simple Precision@K smoke-check metric. The full evaluation
suite (NDCG, MAP, coverage, model comparison) arrives in Week 4 of the
roadmap; later weeks swap this baseline for collaborative filtering,
matrix factorization, and a learning-to-rank re-ranker behind the same
``models.BaseRecommender`` interface.
"""

from __future__ import annotations

from config import build_dataset, parse_args
from models import PopularityRecommender


def precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Fraction of the top-k list that appears in the relevant set."""
    if k == 0:
        return 0.0
    return sum(1 for item in recommended[:k] if item in relevant) / k


def main() -> None:
    """End-to-end smoke run: build data, fit popularity, print P@K."""
    config = parse_args(description=__doc__)
    print(config.describe())
    ratings, train, test, _user_prefs, _item_topics = build_dataset(config)
    print(
        f"Data: {ratings['user'].nunique()} users, {ratings['item'].nunique()} items, "
        f"{len(ratings)} interactions ({len(train)} train / {len(test)} test)"
    )

    model = PopularityRecommender().fit(train)

    print("\nSample recommendations (popularity baseline):")
    for user in (0, 1, 2):
        print(f"  user {user}: top-{config.k} -> {model.recommend(user, n=config.k)}")

    relevant_by_user = test.groupby("user")["item"].apply(set).to_dict()
    scores = [
        precision_at_k(model.recommend(user, n=config.k), relevant, config.k)
        for user, relevant in relevant_by_user.items()
    ]
    mean_precision = sum(scores) / len(scores)
    print(
        f"\nSmoke check: mean Precision@{config.k} = {mean_precision:.4f} "
        f"over {len(scores)} users with held-out items"
    )


if __name__ == "__main__":
    main()
