"""Day 1 end-to-end run: synthetic data -> popularity baseline -> smoke check.

Usage:
    python main.py [--k 10] [--seed 42]

Generates the synthetic interaction dataset, splits it into train/test,
fits the popularity baseline, prints a few sample recommendation lists,
and reports a simple Precision@K smoke-check metric. The full evaluation
suite (NDCG, MAP, coverage, model comparison) arrives in Week 4 of the
roadmap; later weeks swap this baseline for collaborative filtering,
matrix factorization, and a learning-to-rank re-ranker behind the same
``models.BaseRecommender`` interface.
"""

from __future__ import annotations

import argparse

from data import generate_interactions, train_test_split
from models import PopularityRecommender


def precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Fraction of the top-k list that appears in the relevant set."""
    if k == 0:
        return 0.0
    return sum(1 for item in recommended[:k] if item in relevant) / k


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=10, help="list size for the smoke check")
    parser.add_argument("--seed", type=int, default=42, help="data generator seed")
    args = parser.parse_args()

    ratings, _user_prefs, _item_topics = generate_interactions(seed=args.seed)
    train, test = train_test_split(ratings)
    print(
        f"Data: {ratings['user'].nunique()} users, {ratings['item'].nunique()} items, "
        f"{len(ratings)} interactions ({len(train)} train / {len(test)} test)"
    )

    model = PopularityRecommender().fit(train)

    print("\nSample recommendations (popularity baseline):")
    for user in (0, 1, 2):
        print(f"  user {user}: top-{args.k} -> {model.recommend(user, n=args.k)}")

    relevant_by_user = test.groupby("user")["item"].apply(set).to_dict()
    scores = [
        precision_at_k(model.recommend(user, n=args.k), relevant, args.k)
        for user, relevant in relevant_by_user.items()
    ]
    mean_precision = sum(scores) / len(scores)
    print(
        f"\nSmoke check: mean Precision@{args.k} = {mean_precision:.4f} "
        f"over {len(scores)} users with held-out items"
    )


if __name__ == "__main__":
    main()
