"""Score-blending comparison (Day 17): fixed presets, no tuning.

Day 17 asks the question Week 3 was set up for: can a linear
blend of models that each lose to (or merely tie) popularity
beat it by combining what each one has - popularity's precision,
the neighbour models' per-user ordering and coverage, the
1-factor SVD's popularity-equivalent signal? The blend machinery
lives in ``ranking.py``; this script is the measurement.

The component set is the strongest known configuration of each
model family, at the settings its own day established:

* ``popularity`` - the Week 1 reference,
* ``user_knn`` - k = 20 with Day 13's best shrinkage (beta = 10),
* ``item_adj`` - adjusted cosine, k = 5 with beta = 5 (Days 11/13),
* ``svd1`` - SVD at Day 16's best factor count (1). Day 16 showed
  this component is essentially popularity rediscovered, so any
  preset containing both it and popularity double-weights the
  popularity signal; that is stated here, not hidden.

The presets are fixed and pre-stated - equal splits and one
popularity-heavy split, written from the design, **not** searched
against this test split. Day 18 is the tuning day, and it will
tune on a validation split instead. Rows therefore read as "what
these obvious blends do", and the reference rows above them are
the components alone, so a blend is always judged against both
its ingredients and the bar.

Run ``python compare_blending.py`` for the table on the default
dataset.
"""

from __future__ import annotations

import pandas as pd

from compare_baselines import compare_models, format_table
from config import build_dataset, parse_args
from models import (
    BaseRecommender,
    ItemKNNRecommender,
    PopularityRecommender,
    SVDRecommender,
    UserKNNRecommender,
)
from ranking import BlendedRecommender

BLEND_PRESETS: dict[str, dict[str, float]] = {
    "blend_pop_user": {"popularity": 0.5, "user_knn": 0.5},
    "blend_pop_item": {"popularity": 0.5, "item_adj": 0.5},
    "blend_pop_svd": {"popularity": 0.5, "svd1": 0.5},
    "blend_personal_only": {"user_knn": 0.5, "item_adj": 0.5},
    "blend_equal_all": {
        "popularity": 0.25,
        "user_knn": 0.25,
        "item_adj": 0.25,
        "svd1": 0.25,
    },
    "blend_pop_heavy": {
        "popularity": 0.6,
        "user_knn": 0.2,
        "item_adj": 0.1,
        "svd1": 0.1,
    },
}


def blend_components() -> dict[str, BaseRecommender]:
    """The Day 17 component set, each at its own day's best settings."""
    return {
        "popularity": PopularityRecommender(),
        "user_knn": UserKNNRecommender(n_neighbors=20, shrinkage=10.0),
        "item_adj": ItemKNNRecommender(
            n_neighbors=5, similarity="adjusted_cosine", shrinkage=5.0
        ),
        "svd1": SVDRecommender(n_factors=1),
    }


def blending_models() -> dict[str, BaseRecommender]:
    """Reference rows (components alone) plus every preset blend.

    Each blend gets a fresh component set: components are fitted
    by the blend that owns them, so no fitted state is shared
    between rows and every row is an independent fit on the same
    train frame, exactly as the harness treats single models.
    """
    models: dict[str, BaseRecommender] = blend_components()
    for name, weights in BLEND_PRESETS.items():
        models[name] = BlendedRecommender(blend_components(), weights=weights)
    return models


def best_blend(table: pd.DataFrame) -> str:
    """Name of the best blend row in ``table`` by Precision@K.

    Only rows whose name starts with ``blend_`` count - a
    component winning would be reported by the caller against the
    reference rows, not dressed up as a blending result. An table
    with no blend rows is a caller bug and is rejected.
    """
    blends = table[table.index.str.startswith("blend_")]
    if blends.empty:
        raise ValueError("the table has no blend rows")
    return str(blends["precision@k"].idxmax())


def main() -> None:
    """Print components and preset blends on the shared split."""
    config = parse_args(description=__doc__)
    print(config.describe())
    _ratings, train, test, _user_prefs, _item_topics = build_dataset(config)
    table = compare_models(blending_models(), train, test, k=config.k)
    print(format_table(table, k=config.k))
    pop = float(table.loc["popularity", "precision@k"])
    best = best_blend(table)
    score = float(table.loc[best, "precision@k"])
    cov = float(table.loc[best, "coverage@k"])
    verdict = "beats" if score > pop else "does not beat"
    print(
        f"\nReading: best preset blend is {best} at P@{config.k} "
        f"{score:.4f}, which {verdict} popularity {pop:.4f}, with "
        f"coverage {cov:.4f} vs popularity's "
        f"{float(table.loc['popularity', 'coverage@k']):.4f}.\n"
        "These weights are fixed presets, not tuned - Day 18 tunes "
        "weights on a\nvalidation split before any test-split claim "
        "is made about a tuned blend."
    )


if __name__ == "__main__":
    main()
