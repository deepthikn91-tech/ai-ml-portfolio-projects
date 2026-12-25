"""Neighbourhood-size (k) sweep for kNN models (Day 11).

Days 8-10 all used ``n_neighbors=20`` because that was the constructor
default, not because anyone measured it. Day 11 measures it: the same
Day 3 harness, the same shared split, sweeping the neighbourhood size
for the two kNN axes that carried signal:

* ``user_knn`` - user-based kNN, cosine over user-mean-centred ratings
  (Day 8),
* ``item_adjusted`` - item-based kNN with adjusted cosine, the best
  item variant from Day 10 (user-mean centring).

Popularity is included once as the fixed reference (it has no
neighbourhood to sweep). Plain item cosine is left out on purpose:
Day 10 already showed its failure is centring, not neighbourhood
size, and re-sweeping a diagnosed dead end would pad the table.

The sweep values are geometric-ish - 1, 5, 10, 20, 40, 80 - so the
table can show both ends of the trade-off: a neighbourhood of 1 is a
single nearest neighbour (high variance, maximally personal), while
80 neighbours for user-kNN is more than a quarter of all 300 users
(the model stops being local and starts averaging the crowd).

Run ``python sweep_knn.py`` for the table on the default dataset.
"""

from __future__ import annotations

import pandas as pd

from compare_baselines import compare_models
from config import build_dataset, parse_args
from models import ItemKNNRecommender, PopularityRecommender, UserKNNRecommender

DEFAULT_NEIGHBORHOODS: tuple[int, ...] = (1, 5, 10, 20, 40, 80)


def validate_neighborhoods(neighborhoods: tuple[int, ...]) -> tuple[int, ...]:
    """Return ``neighborhoods`` unchanged, rejecting unusable sweeps.

    A sweep needs at least two distinct positive sizes: one size is
    not a sweep, a duplicate would silently rerun the same model, and
    a non-positive size is rejected by the models anyway - failing
    here gives one clear message before any model is fitted.
    """
    values = tuple(int(n) for n in neighborhoods)
    if len(values) < 2:
        raise ValueError(f"a sweep needs at least 2 sizes, got {values}")
    if any(n < 1 for n in values):
        raise ValueError(f"neighbourhood sizes must be >= 1, got {values}")
    if len(set(values)) != len(values):
        raise ValueError(f"neighbourhood sizes must be distinct, got {values}")
    return values


def run_sweep(
    train: pd.DataFrame,
    test: pd.DataFrame,
    neighborhoods: tuple[int, ...] = DEFAULT_NEIGHBORHOODS,
    k: int = 10,
) -> pd.DataFrame:
    """Fit both kNN models at each neighbourhood size on one split.

    Returns a long table with one row per (model, n_neighbors) plus a
    single ``popularity`` row with ``n_neighbors`` set to 0 (it has no
    neighbourhood; 0 keeps the column numeric without inventing one).
    Rows keep sweep order, model first, so the table reads as the
    experiment was run.
    """
    sizes = validate_neighborhoods(neighborhoods)
    rows: list[pd.DataFrame] = []
    reference = compare_models(
        {"popularity": PopularityRecommender()}, train, test, k=k
    )
    reference.insert(0, "n_neighbors", 0)
    reference.insert(0, "model", "popularity")
    rows.append(reference.reset_index(drop=True))
    for n in sizes:
        models = {
            "user_knn": UserKNNRecommender(n_neighbors=n),
            "item_adjusted": ItemKNNRecommender(
                n_neighbors=n, similarity="adjusted_cosine"
            ),
        }
        table = compare_models(models, train, test, k=k)
        table.insert(0, "n_neighbors", n)
        table.insert(0, "model", list(models))
        rows.append(table.reset_index(drop=True))
    return pd.concat(rows, ignore_index=True)


def best_by_model(table: pd.DataFrame, metric: str = "precision@k") -> pd.DataFrame:
    """Return, per swept model, the row with the best ``metric`` value.

    Popularity is excluded (it has no neighbourhood to choose).
    Ties go to the smaller neighbourhood: the same precision from
    fewer neighbours is the cheaper, more local model, and a sweep
    report should not recommend size it did not need.
    """
    swept = table[table["model"] != "popularity"]
    ordered = swept.sort_values(
        ["model", metric, "n_neighbors"],
        ascending=[True, False, True],
    )
    return ordered.groupby("model", sort=True).head(1).reset_index(drop=True)


def format_sweep(table: pd.DataFrame, k: int) -> str:
    """Render a sweep table as plain text for the terminal/README."""
    header = (
        f"{'model':<14} {'neigh':>6} {'P@' + str(k):>8} {'R@' + str(k):>8} "
        f"{'Hit@' + str(k):>8} {'Cov@' + str(k):>8}"
    )
    lines = ["Neighbourhood sweep", "-------------------", header]
    for _, row in table.iterrows():
        lines.append(
            f"{row['model']:<14} {int(row['n_neighbors']):>6} "
            f"{row['precision@k']:>8.4f} {row['recall@k']:>8.4f} "
            f"{row['hit_rate@k']:>8.4f} {row['coverage@k']:>8.4f}"
        )
    return "\n".join(lines)


def main() -> None:
    """Print the neighbourhood sweep and its best-per-model rows."""
    config = parse_args(description=__doc__)
    print(config.describe())
    _ratings, train, test, _user_prefs, _item_topics = build_dataset(config)
    table = run_sweep(train, test, k=config.k)
    print(format_sweep(table, k=config.k))
    best = best_by_model(table)
    pop = float(
        table.loc[table["model"] == "popularity", "precision@k"].iloc[0]
    )
    print(f"\nPopularity reference: P@{config.k} {pop:.4f} (no neighbourhood).")
    for _, row in best.iterrows():
        print(
            f"Best {row['model']}: n_neighbors={int(row['n_neighbors'])} "
            f"at P@{config.k} {row['precision@k']:.4f}."
        )
    print(
        "Reading: the numbers are reported as measured; Day 12 adds "
        "rating\nprediction (RMSE/MAE) alongside this ranking output."
    )


if __name__ == "__main__":
    main()
