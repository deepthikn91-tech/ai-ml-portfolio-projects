"""Baseline comparison harness (Day 3).

Week 1 ends with three non-personalized baselines - random, most-recent,
and popularity - and no personalized model yet. That is deliberate: a
comparison harness built *before* the interesting models arrive cannot
be quietly tuned to flatter them. This module fits any set of
``BaseRecommender`` models on the same train split and scores them on
the same test split with the same ranking metrics:

* ``precision@k`` - fraction of each top-k list that is held out,
* ``recall@k`` - fraction of each user's held-out items recovered in k,
* ``hit_rate@k`` - fraction of users with at least one held-out hit,
* ``coverage@k`` - fraction of the catalog any top-k list ever surfaces.

The full evaluation suite (NDCG, MAP, novelty) arrives in Week 4 as
``evaluate.py``; the metric definitions here are the simple forms of
Precision/Recall@K so the Week 4 numbers stay comparable with these.

Run ``python compare_baselines.py`` for the table on the default
dataset, or import :func:`compare_models` to score a custom model set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import build_dataset, parse_args
from models import (
    BaseRecommender,
    MostRecentRecommender,
    PopularityRecommender,
    RandomRecommender,
)


def precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Fraction of the top-k list that appears in the relevant set."""
    if k == 0:
        return 0.0
    return sum(1 for item in recommended[:k] if item in relevant) / k


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Fraction of the relevant set recovered in the top-k list."""
    if not relevant:
        return 0.0
    return sum(1 for item in recommended[:k] if item in relevant) / len(relevant)


def evaluate_model(
    model: BaseRecommender,
    test: pd.DataFrame,
    n_items: int,
    k: int = 10,
) -> dict:
    """Score one fitted model on a per-user holdout frame."""
    relevant_by_user = test.groupby("user")["item"].apply(set).to_dict()
    precisions, recalls, hits = [], [], []
    surfaced: set[int] = set()
    for user, relevant in relevant_by_user.items():
        recs = model.recommend(int(user), n=k)
        surfaced.update(recs)
        precisions.append(precision_at_k(recs, relevant, k))
        recalls.append(recall_at_k(recs, relevant, k))
        hits.append(1.0 if any(item in relevant for item in recs) else 0.0)
    if not precisions:
        return {
            "precision@k": 0.0,
            "recall@k": 0.0,
            "hit_rate@k": 0.0,
            "coverage@k": 0.0,
            "n_users": 0,
        }
    return {
        "precision@k": float(np.mean(precisions)),
        "recall@k": float(np.mean(recalls)),
        "hit_rate@k": float(np.mean(hits)),
        "coverage@k": len(surfaced) / n_items if n_items else 0.0,
        "n_users": len(precisions),
    }


def compare_models(
    models: dict[str, BaseRecommender],
    train: pd.DataFrame,
    test: pd.DataFrame,
    k: int = 10,
) -> pd.DataFrame:
    """Fit each model on ``train`` and return a metric table indexed by name.

    Rows keep the caller's order, so a report reads floor-first
    (random, most-recent, popularity) rather than winner-first.
    """
    n_items = int(max(train["item"].max(), test["item"].max())) + 1
    rows = {}
    for name, model in models.items():
        model.fit(train)
        rows[name] = evaluate_model(model, test, n_items=n_items, k=k)
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "model"
    return table


def default_baselines() -> dict[str, BaseRecommender]:
    """The Week 1 reference set, floor first."""
    return {
        "random": RandomRecommender(),
        "most_recent": MostRecentRecommender(),
        "popularity": PopularityRecommender(),
    }


def format_table(table: pd.DataFrame, k: int) -> str:
    """Render a comparison table as plain text for the terminal/README."""
    header = (
        f"{'model':<14} {'P@' + str(k):>8} {'R@' + str(k):>8} "
        f"{'Hit@' + str(k):>8} {'Cov@' + str(k):>8} {'users':>7}"
    )
    lines = ["Baseline comparison", "-------------------", header]
    for name, row in table.iterrows():
        lines.append(
            f"{name:<14} {row['precision@k']:>8.4f} {row['recall@k']:>8.4f} "
            f"{row['hit_rate@k']:>8.4f} {row['coverage@k']:>8.4f} "
            f"{int(row['n_users']):>7}"
        )
    return "\n".join(lines)


def main() -> None:
    """Print the baseline comparison table for a config."""
    config = parse_args(description=__doc__)
    print(config.describe())
    _ratings, train, test, _user_prefs, _item_topics = build_dataset(config)
    table = compare_models(default_baselines(), train, test, k=config.k)
    print(format_table(table, k=config.k))
    print(
        "\nReading: random is the floor, most-recent tests whether "
        "interaction\norder leaks signal, popularity is the reference "
        "personalized models must beat."
    )


if __name__ == "__main__":
    main()
