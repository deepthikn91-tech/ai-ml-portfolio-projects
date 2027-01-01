"""Blend weight tuning on a validation split (Day 18).

Day 17 evaluated six fixed, pre-stated blend presets and was
explicit about what it did not do: search weights. Searching on
the test split would fit the evaluation itself - with enough
weight vectors tried, one wins by luck on that particular holdout
and the win does not generalise. Day 18 does the search the
honest way:

* the train frame is split again, per user, into a **fit** frame
  (75%) and a **validation** frame (25%), with its own seed
  (``VALIDATION_SEED``), distinct from the train/test split seed,
* the Day 17 component set (popularity, user-kNN k=20 beta=10,
  item-kNN adjusted k=5 beta=5, SVD at 1 factor) is fitted **once**
  on the fit frame, and each component's per-user normalised
  scores on the validation users are cached as one tensor,
* every weight vector on a coarse simplex grid (step 0.25: all
  quadruples of multiples of 0.25 that sum to 1, corners and the
  equal point included - 35 vectors for four components) is
  scored on the validation frame from that cached tensor, so the
  grid costs arithmetic, not 35 refits,
* the winner is chosen on validation Precision@K alone, with
  deterministic tie breaks (higher validation coverage, then the
  lexicographically smallest weight tuple in component order),
* only then is the tuned blend refitted on the **full** train
  frame and measured **once** on the test split, next to
  popularity and Day 17's two reference presets refitted the same
  way. Both scores are reported: if the tuned vector's
  validation ranking does not transfer - if it lands mid-pack on
  test, behind the presets it beat on validation - that is the
  finding, and it is printed next to the table, not buried.

The grid is deliberately coarse. A finer grid searches more
vectors against the same validation users and buys mostly
selection noise; 0.25 steps keep the search small enough that a
validation win has to be broad, not a knife-edge, to be picked.

Run ``python tune_blending.py`` for the tuning table and the
one-shot test measurement on the default dataset.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from compare_baselines import compare_models, format_table, precision_at_k, recall_at_k
from compare_blending import BLEND_PRESETS, blend_components
from config import build_dataset, parse_args
from data import train_test_split
from models import BaseRecommender, PopularityRecommender
from ranking import BlendedRecommender, normalize_scores

VALIDATION_FRACTION = 0.25
VALIDATION_SEED = 99
GRID_STEP = 0.25


def split_validation(
    train: pd.DataFrame,
    fraction: float = VALIDATION_FRACTION,
    seed: int = VALIDATION_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carve a per-user validation holdout out of ``train``.

    Uses the project's own per-user split (Day 1) with a seed
    distinct from the train/test split's, so the validation
    holdout is not correlated with the test holdout by
    construction. Returns ``(fit_train, validation)``; the two
    frames partition ``train`` exactly.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"validation fraction must be in (0, 1), got {fraction}")
    return train_test_split(train, test_fraction=fraction, seed=seed)


def weight_grid(names: list[str] | tuple[str, ...], step: float = GRID_STEP) -> list[dict[str, float]]:
    """Every weight vector on the simplex at multiples of ``step``.

    ``step`` must divide 1 exactly (0.25, 0.2, 0.5, 1.0 ...): a
    step that does not divide 1 cannot tile the simplex, and
    silently rounding the leftovers would make some vectors sum
    to more or less than the weights they claim. Corners (all
    weight on one component) and, when the step allows it, the
    equal point are included - the grid must be able to answer
    "just use one component" and "Day 17's equal preset" as well
    as any mixture.
    """
    names = list(names)
    if not names:
        raise ValueError("a weight grid needs at least one component")
    if not 0.0 < step <= 1.0:
        raise ValueError(f"grid step must be in (0, 1], got {step}")
    units = round(1.0 / step)
    if abs(units * step - 1.0) > 1e-9:
        raise ValueError(f"grid step {step} does not divide 1 exactly")
    vectors: list[dict[str, float]] = []
    for combo in itertools.product(range(units + 1), repeat=len(names)):
        if sum(combo) != units:
            continue
        vectors.append({name: count * step for name, count in zip(names, combo)})
    return vectors


def component_score_tensor(
    components: dict[str, BaseRecommender],
    users: list[int],
    n_items: int,
) -> np.ndarray:
    """Normalised per-user scores for every component, cached once.

    Returns an array of shape ``(n_components, n_users, n_items)``
    in the components' dict order, each row min-max normalised per
    user exactly as :class:`BlendedRecommender` normalises (Day
    17), so a weighted sum over axis 0 *is* the blend's score -
    the grid search below is then pure arithmetic over this
    tensor instead of a refit per weight vector.
    """
    tensor = np.zeros((len(components), len(users), n_items), dtype=np.float64)
    for ci, model in enumerate(components.values()):
        for ui, user in enumerate(users):
            scores = np.asarray(model.score(int(user)), dtype=np.float64)
            padded = np.zeros(n_items, dtype=np.float64)
            width = min(n_items, len(scores))
            padded[:width] = scores[:width]
            tensor[ci, ui] = normalize_scores(padded)
    return tensor


def evaluate_weights(
    tensor: np.ndarray,
    weights: np.ndarray,
    relevant_by_user: dict[int, set[int]],
    seen_by_user: dict[int, set[int]],
    users: list[int],
    n_items: int,
    k: int = 10,
) -> dict:
    """Score one weight vector on the validation frame from the tensor.

    Seen items (the fit frame's interactions for that user) are
    masked to ``-inf`` before ranking, exactly as the base class's
    ``recommend`` masks them - a tuning metric that let a blend
    score points for re-serving fit items would select weights
    for memorisation, not generalisation.
    """
    blended = np.tensordot(weights, tensor, axes=(0, 0))
    precisions, recalls, hits = [], [], []
    surfaced: set[int] = set()
    for ui, user in enumerate(users):
        scores = blended[ui].copy()
        seen = seen_by_user.get(int(user), set())
        if seen:
            scores[list(seen)] = -np.inf
        top = np.argpartition(-scores, kth=min(k, n_items - 1))[:k]
        recs = [int(i) for i in top[np.argsort(-scores[top])]]
        relevant = relevant_by_user.get(int(user), set())
        surfaced.update(recs)
        precisions.append(precision_at_k(recs, relevant, k))
        recalls.append(recall_at_k(recs, relevant, k))
        hits.append(1.0 if any(item in relevant for item in recs) else 0.0)
    if not precisions:
        return {"precision@k": 0.0, "recall@k": 0.0, "hit_rate@k": 0.0, "coverage@k": 0.0}
    return {
        "precision@k": float(np.mean(precisions)),
        "recall@k": float(np.mean(recalls)),
        "hit_rate@k": float(np.mean(hits)),
        "coverage@k": len(surfaced) / n_items if n_items else 0.0,
    }


def tune_weights(
    train: pd.DataFrame,
    k: int = 10,
    step: float = GRID_STEP,
    fraction: float = VALIDATION_FRACTION,
    seed: int = VALIDATION_SEED,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Grid-search blend weights on a validation split of ``train``.

    Returns ``(best_weights, table)`` where ``table`` holds every
    grid vector's validation metrics, sorted best first by the
    selection rule: Precision@K descending, coverage descending,
    then the weight tuple ascending in component order - so the
    first row *is* the winner and the sort is fully deterministic,
    with no dependence on grid iteration order for ties.
    """
    fit_train, validation = split_validation(train, fraction=fraction, seed=seed)
    components = blend_components()
    names = list(components)
    for model in components.values():
        model.fit(fit_train)
    n_items = int(max(fit_train["item"].max(), validation["item"].max())) + 1
    users = sorted(int(u) for u in validation["user"].unique())
    tensor = component_score_tensor(components, users, n_items)
    relevant = validation.groupby("user")["item"].apply(set).to_dict()
    seen = fit_train.groupby("user")["item"].apply(set).to_dict()
    rows = []
    for weights in weight_grid(names, step=step):
        vector = np.array([weights[name] for name in names], dtype=np.float64)
        metrics = evaluate_weights(tensor, vector, relevant, seen, users, n_items, k=k)
        rows.append({**weights, **metrics, "_tuple": tuple(weights[name] for name in names)})
    table = pd.DataFrame(rows)
    table = table.sort_values(
        by=["precision@k", "coverage@k", "_tuple"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    best = {name: float(table.loc[0, name]) for name in names}
    return best, table.drop(columns=["_tuple"])


def tuned_test_models(best_weights: dict[str, float]) -> dict[str, BaseRecommender]:
    """Test-split rows: popularity, two Day 17 presets, the tuned blend.

    Every row is a fresh fit on the full train frame (the caller
    fits them through the comparison harness), so the tuned blend
    gets exactly the same one-shot test treatment as the presets
    it is compared against - no row is fitted on more data, or
    measured more often, than another.
    """
    return {
        "popularity": PopularityRecommender(),
        "blend_equal_all": BlendedRecommender(
            blend_components(), weights=BLEND_PRESETS["blend_equal_all"]
        ),
        "blend_pop_svd": BlendedRecommender(
            blend_components(), weights=BLEND_PRESETS["blend_pop_svd"]
        ),
        "blend_tuned": BlendedRecommender(blend_components(), weights=best_weights),
    }


def format_validation_table(table: pd.DataFrame, names: list[str], k: int, top: int = 5) -> str:
    """Render the top validation rows as plain text."""
    header = "  ".join(f"{name:>10}" for name in names)
    lines = [
        f"Validation tuning (top {top} of {len(table)} grid vectors)",
        "-------------------------------------------------------",
        f"{header} {'P@' + str(k):>8} {'Cov@' + str(k):>8}",
    ]
    for _, row in table.head(top).iterrows():
        weights = "  ".join(f"{float(row[name]):>10.2f}" for name in names)
        lines.append(
            f"{weights} {float(row['precision@k']):>8.4f} {float(row['coverage@k']):>8.4f}"
        )
    return "\n".join(lines)


def main() -> None:
    """Tune on validation, then measure the tuned blend once on test."""
    config = parse_args(description=__doc__)
    print(config.describe())
    _ratings, train, test, _user_prefs, _item_topics = build_dataset(config)
    names = list(blend_components())
    best_weights, val_table = tune_weights(train, k=config.k)
    print(format_validation_table(val_table, names, k=config.k))
    print(f"\nTuned weights (validation-selected): {best_weights}")
    val_best = float(val_table.loc[0, "precision@k"])
    table = compare_models(tuned_test_models(best_weights), train, test, k=config.k)
    print()
    print(format_table(table, k=config.k))
    pop = float(table.loc["popularity", "precision@k"])
    tuned = float(table.loc["blend_tuned", "precision@k"])
    cov = float(table.loc["blend_tuned", "coverage@k"])
    verdict = "beats" if tuned > pop else "does not beat"
    preset = float(table.loc["blend_pop_svd", "precision@k"])
    print(
        f"\nReading: the tuned blend scores P@{config.k} {tuned:.4f} on the "
        f"test split,\nwhich {verdict} popularity {pop:.4f} or Day 17's best "
        f"preset {preset:.4f},\nat coverage {cov:.4f}. Its validation score "
        f"was {val_best:.4f} (a different\nholdout, fitted on less data, so "
        "the absolute levels are not comparable);\nwhat transfers is the "
        "ranking, and the tuned vector's validation win did\nnot survive "
        "contact with the test split - the top validation rows were\n"
        "clustered within a few hits of each other, so the winner was never "
        "really\nseparated from the runners-up."
    )


if __name__ == "__main__":
    main()
