"""Sparse users and similarity shrinkage (Day 13).

A similarity is an estimate, and like every estimate it has a sample
size behind it. Cosine between two users who co-rated 24 items means
something; cosine between two users who co-rated exactly one item -
both gave the same blockbuster 5 stars - is a coin that happened to
land heads, yet Days 8-10's models weight the two identically. The
same holds on the item axis and, more basically, for the users
themselves: a user with 3 train ratings gives every model almost
nothing to work with, and no reweighting manufactures the missing
ratings.

Day 13 separates the two problems:

* **Similarity shrinkage** (significance weighting, Herlocker et
  al.): multiply each similarity by ``n_co / (n_co + beta)``, where
  ``n_co`` is the pair's co-rating count. At ``n_co = beta`` the
  similarity is halved; well-supported similarities barely move.
  ``beta = 0`` is the unshrunk Days 8-10 behaviour. Both kNN models
  accept it as their ``shrinkage`` constructor argument; this module
  sweeps it.
* **Sparse users**: the default split gives every user exactly 24
  train ratings, so sparsity is simulated the honest way - truncate
  every user's train history to its first ``m`` interactions (the
  Day 5 warmth trick, applied to all users instead of a sample) -
  and measure raw vs shrunk user-kNN against popularity at each
  ``m``. Truncation shrinks the evidence; shrinkage only decides
  how much to trust what remains.

Run ``python shrinkage.py`` for both tables on the default dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from compare_baselines import evaluate_model
from config import build_dataset, parse_args
from models import ItemKNNRecommender, PopularityRecommender, UserKNNRecommender

DEFAULT_BETAS = (0.0, 5.0, 10.0, 25.0, 50.0, 100.0)
DEFAULT_KEEPS = (3, 5, 10, 24)


def shrink_factor(n_co: float, beta: float) -> float:
    """The shrinkage multiplier ``n_co / (n_co + beta)`` for one pair.

    ``beta = 0`` returns 1.0 for any positive count (no shrinkage);
    a pair with no co-ratings gets 0.0 whatever ``beta`` is - there
    is no similarity to trust in the first place.
    """
    if beta < 0:
        raise ValueError(f"beta must be >= 0, got {beta}")
    if n_co < 0:
        raise ValueError(f"n_co must be >= 0, got {n_co}")
    if n_co == 0:
        return 0.0
    return float(n_co / (n_co + beta))


def validate_betas(betas) -> tuple:
    """Return ``betas`` as a tuple, rejecting unusable sweeps.

    A sweep needs at least two distinct non-negative values and must
    include 0 - without the unshrunk row there is no baseline to say
    whether shrinkage helped at all.
    """
    values = tuple(float(b) for b in betas)
    if len(values) < 2:
        raise ValueError("a shrinkage sweep needs at least two betas")
    if len(set(values)) != len(values):
        raise ValueError(f"betas must be distinct, got {values}")
    if any(b < 0 for b in values):
        raise ValueError(f"betas must be >= 0, got {values}")
    if 0.0 not in values:
        raise ValueError("a shrinkage sweep must include beta=0 (unshrunk)")
    return values


def truncate_train(train: pd.DataFrame, keep: int) -> pd.DataFrame:
    """Keep only the first ``keep`` train interactions of every user.

    Row order is the arrival order (the same convention Day 5's
    warmth simulation and Day 3's recency baseline use), so "first"
    means earliest, not best. ``keep`` larger than a user's history
    keeps that history whole.
    """
    if keep < 1:
        raise ValueError(f"keep must be >= 1, got {keep}")
    return (
        train.groupby("user", group_keys=False)
        .head(keep)
        .reset_index(drop=True)
    )


def sweep_shrinkage(
    train: pd.DataFrame,
    test: pd.DataFrame,
    betas=DEFAULT_BETAS,
    k: int = 10,
) -> pd.DataFrame:
    """Ranking table for both kNN axes across shrinkage strengths.

    User-kNN uses its Day 8 neighbourhood (20) and item-kNN the
    adjusted-cosine form Day 10 identified, at its Day 11-preferred
    small neighbourhood (5) - the sweep varies one thing at a time,
    the shrinkage, on each axis's best-known configuration.
    """
    betas = validate_betas(betas)
    n_items = int(max(train["item"].max(), test["item"].max())) + 1
    rows = {}
    popularity = PopularityRecommender().fit(train)
    rows["popularity"] = {"beta": np.nan, **evaluate_model(
        popularity, test, n_items=n_items, k=k)}
    for beta in betas:
        user_knn = UserKNNRecommender(n_neighbors=20, shrinkage=beta).fit(train)
        rows[f"user_knn beta={beta:g}"] = {"beta": beta, **evaluate_model(
            user_knn, test, n_items=n_items, k=k)}
        item_knn = ItemKNNRecommender(
            n_neighbors=5, similarity="adjusted_cosine", shrinkage=beta
        ).fit(train)
        rows[f"item_adjusted beta={beta:g}"] = {"beta": beta, **evaluate_model(
            item_knn, test, n_items=n_items, k=k)}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "model"
    return table


def best_beta(table: pd.DataFrame, prefix: str) -> float:
    """The beta with the highest Precision@K among rows named ``prefix``.

    Ties break toward the smaller beta (less intervention wins a
    tie). Rows without a beta (the popularity reference) are ignored.
    """
    subset = table[table.index.str.startswith(prefix)].dropna(subset=["beta"])
    if subset.empty:
        raise ValueError(f"no rows starting with {prefix!r} in the table")
    best = subset["precision@k"].max()
    return float(subset.loc[subset["precision@k"] == best, "beta"].min())


def sparse_user_table(
    train: pd.DataFrame,
    test: pd.DataFrame,
    keeps=DEFAULT_KEEPS,
    beta: float = 25.0,
    k: int = 10,
) -> pd.DataFrame:
    """Popularity vs raw vs shrunk user-kNN as train histories shrink.

    Every user is truncated to ``keep`` interactions, so the whole
    table is the sparse regime, not a diluted sample of it (contrast
    Day 5, where only sampled users were thinned). The shrunk model
    uses the fixed ``beta`` above, chosen before this table is run -
    tuning beta on the sparse table and then reporting that same
    table would be fitting the evaluation.
    """
    if beta <= 0:
        raise ValueError("the sparse table needs a positive shrinkage beta")
    n_items = int(max(train["item"].max(), test["item"].max())) + 1
    rows = {}
    for keep in keeps:
        if keep < 1:
            raise ValueError(f"keep must be >= 1, got {keep}")
        thin = truncate_train(train, keep)
        for name, model in (
            ("popularity", PopularityRecommender()),
            ("user_knn raw", UserKNNRecommender(n_neighbors=20)),
            ("user_knn shrunk", UserKNNRecommender(
                n_neighbors=20, shrinkage=beta)),
        ):
            model.fit(thin)
            rows[f"keep={keep} {name}"] = {
                "keep": keep, "model_name": name,
                **evaluate_model(model, test, n_items=n_items, k=k),
            }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "run"
    return table


def format_sweep(table: pd.DataFrame, k: int) -> str:
    """Render the shrinkage sweep table as plain text."""
    header = (
        f"{'model':<24} {'beta':>6} {'P@' + str(k):>8} {'R@' + str(k):>8} "
        f"{'Hit@' + str(k):>8} {'Cov@' + str(k):>8}"
    )
    lines = ["Similarity shrinkage sweep", "--------------------------", header]
    for name, row in table.iterrows():
        beta_s = f"{row['beta']:>6g}" if pd.notna(row["beta"]) else f"{'-':>6}"
        lines.append(
            f"{name:<24} {beta_s} {row['precision@k']:>8.4f} "
            f"{row['recall@k']:>8.4f} {row['hit_rate@k']:>8.4f} "
            f"{row['coverage@k']:>8.4f}"
        )
    return "\n".join(lines)


def format_sparse(table: pd.DataFrame, k: int) -> str:
    """Render the sparse-user table as plain text."""
    header = (
        f"{'run':<24} {'P@' + str(k):>8} {'R@' + str(k):>8} "
        f"{'Hit@' + str(k):>8} {'Cov@' + str(k):>8}"
    )
    lines = ["Sparse users (all users truncated)", "-----------------------------------", header]
    for name, row in table.iterrows():
        lines.append(
            f"{name:<24} {row['precision@k']:>8.4f} {row['recall@k']:>8.4f} "
            f"{row['hit_rate@k']:>8.4f} {row['coverage@k']:>8.4f}"
        )
    return "\n".join(lines)


def main() -> None:
    """Print the shrinkage sweep and the sparse-user table."""
    config = parse_args(description=__doc__)
    print(config.describe())
    _ratings, train, test, _user_prefs, _item_topics = build_dataset(config)
    sweep = sweep_shrinkage(train, test, k=config.k)
    print(format_sweep(sweep, k=config.k))
    print(
        f"\nbest beta: user_knn {best_beta(sweep, 'user_knn'):g}, "
        f"item_adjusted {best_beta(sweep, 'item_adjusted'):g}"
    )
    sparse = sparse_user_table(train, test, k=config.k)
    print()
    print(format_sparse(sparse, k=config.k))
    print(
        "\nReading: shrinkage reweights evidence, it does not create "
        "it - watch\nwhether the sparse table's gap to popularity closes "
        "at all as histories\nthin, whatever beta does on the full split."
    )


if __name__ == "__main__":
    main()
