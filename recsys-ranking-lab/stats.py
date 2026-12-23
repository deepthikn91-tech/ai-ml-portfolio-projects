"""Interaction statistics report for the synthetic dataset (Day 2).

``data.py`` generates the interactions, but a generator you cannot inspect
is a generator you cannot trust. This module summarizes a ratings frame so
every later modeling day starts from known facts about the data:

* scale - users, items, interactions, matrix density / sparsity,
* ratings - mean, standard deviation, and the full 1-5 distribution,
* activity - interactions per user and per item (min / median / max),
* popularity concentration - the share of interactions captured by the
  top 10% of items, and the Gini coefficient of per-item counts. A
  recommender dataset where a handful of items take almost everything
  needs popularity-bias handling (planned for Day 20); one where counts
  are flat makes the popularity baseline a strawman,
* split health - train/test sizes and how many users and items appear
  only in train (cold in test) after :func:`data.train_test_split`.

Pure numpy/pandas, like the rest of the project. Run ``python stats.py``
for the report on the default dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import build_dataset, parse_args


def gini(values: np.ndarray) -> float:
    """Gini coefficient of a non-negative array (0 = equal, 1 = concentrated)."""
    values = np.sort(np.asarray(values, dtype=np.float64))
    n = len(values)
    if n == 0 or values.sum() == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((2.0 * (index * values).sum() / (n * values.sum())) - (n + 1) / n)


def dataset_report(ratings: pd.DataFrame) -> dict:
    """Compute the headline statistics for one ratings DataFrame."""
    n_users = int(ratings["user"].nunique())
    n_items = int(ratings["item"].nunique())
    n_interactions = int(len(ratings))

    per_user = ratings.groupby("user").size()
    per_item = ratings.groupby("item").size()
    top_decile_cutoff = max(1, int(round(0.10 * n_items)))
    top_share = float(per_item.nlargest(top_decile_cutoff).sum() / n_interactions)

    return {
        "n_users": n_users,
        "n_items": n_items,
        "n_interactions": n_interactions,
        "density": n_interactions / (n_users * n_items),
        "rating_mean": float(ratings["rating"].mean()),
        "rating_std": float(ratings["rating"].std()),
        "rating_distribution": {
            int(rating): int(count)
            for rating, count in ratings["rating"].value_counts().sort_index().items()
        },
        "interactions_per_user": {
            "min": int(per_user.min()),
            "median": float(per_user.median()),
            "max": int(per_user.max()),
        },
        "interactions_per_item": {
            "min": int(per_item.min()),
            "median": float(per_item.median()),
            "max": int(per_item.max()),
        },
        "top_10pct_item_share": top_share,
        "item_count_gini": gini(per_item.to_numpy()),
        "duplicate_user_item_pairs": int(ratings.duplicated(subset=["user", "item"]).sum()),
    }


def split_report(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Summarize a train/test split: sizes and cold users/items in test."""
    train_users, test_users = set(train["user"]), set(test["user"])
    train_items, test_items = set(train["item"]), set(test["item"])
    overlap_pairs = len(
        set(map(tuple, train[["user", "item"]].to_numpy()))
        & set(map(tuple, test[["user", "item"]].to_numpy()))
    )
    return {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "test_fraction_actual": len(test) / (len(train) + len(test)),
        "users_only_in_train": len(train_users - test_users),
        "items_only_in_train": len(train_items - test_items),
        "overlapping_user_item_pairs": overlap_pairs,
    }


def format_report(report: dict, split: dict | None = None) -> str:
    """Render :func:`dataset_report` (and an optional split report) as text."""
    lines = [
        "Dataset statistics",
        "------------------",
        f"Users:            {report['n_users']}",
        f"Items:            {report['n_items']}",
        f"Interactions:     {report['n_interactions']}",
        f"Density:          {report['density']:.4f} "
        f"(sparsity {1.0 - report['density']:.4f})",
        f"Rating mean/std:  {report['rating_mean']:.3f} / {report['rating_std']:.3f}",
        "Rating distribution (1-5): "
        + ", ".join(
            f"{rating}: {count}"
            for rating, count in sorted(report["rating_distribution"].items())
        ),
        f"Per user (min/median/max): "
        f"{report['interactions_per_user']['min']} / "
        f"{report['interactions_per_user']['median']:.0f} / "
        f"{report['interactions_per_user']['max']}",
        f"Per item (min/median/max): "
        f"{report['interactions_per_item']['min']} / "
        f"{report['interactions_per_item']['median']:.0f} / "
        f"{report['interactions_per_item']['max']}",
        f"Top 10% of items take {report['top_10pct_item_share']:.1%} of interactions",
        f"Item-count Gini:  {report['item_count_gini']:.3f}",
        f"Duplicate user-item pairs: {report['duplicate_user_item_pairs']}",
    ]
    if split is not None:
        lines += [
            "",
            "Train/test split",
            "----------------",
            f"Train / test:     {split['n_train']} / {split['n_test']} "
            f"({split['test_fraction_actual']:.1%} held out)",
            f"Users only in train:  {split['users_only_in_train']}",
            f"Items only in train:  {split['items_only_in_train']}",
            f"Overlapping user-item pairs: {split['overlapping_user_item_pairs']}",
        ]
    return "\n".join(lines)


def main() -> None:
    """Print the dataset and split statistics report for a config."""
    config = parse_args(description=__doc__)
    print(config.describe())
    ratings, train, test, _user_prefs, _item_topics = build_dataset(config)
    print(format_report(dataset_report(ratings), split_report(train, test)))


if __name__ == "__main__":
    main()
