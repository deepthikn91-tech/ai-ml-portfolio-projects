"""Latent factor count sweep and factor interpretability (Day 16).

Day 15 measured truncated SVD at one untuned default - 20 factors,
P@10 0.0417 - and deliberately made no claim about the model class
from it: a quick probe already showed the factor count moves the
number a lot, toward *fewer* factors. Day 16 is that sweep, run
properly on the shared split with the Day 3 harness, plus the
interpretability notes the roadmap promised.

The sweep covers 1, 2, 5, 10, 20, 50 and 100 factors. Two patterns
are visible before any model is fitted, and the table tests both:

* **Truncation is the regularizer.** Keeping every factor would
  reconstruct the centred matrix exactly - including its noise and
  its zero-imputed missing entries - so more factors means a more
  faithful reconstruction of *train*, not necessarily a better
  ranking of *held-out* items. The ``energy`` column (share of
  centred-matrix energy retained) makes that trade-off explicit:
  it rises monotonically with the factor count whatever precision
  does.
* **The first factor is popularity, not taste.** The centred
  matrix's dominant direction of co-variation is how much an item
  is rated at all, because the generator samples held-out items
  with a popularity bias. The interpretability helpers below test
  that claim instead of asserting it: the correlation of each
  item factor with the item interaction counts, and with each of
  the generator's true item-topic columns.

Interpretability, honestly bounded: a latent factor is a direction
in item space, not a topic. SVD factors are only identified up to
rotation within equal-singular-value subspaces, and even with
distinct singular values each factor is in general a *mixture* of
the generator's topics. So this module reports correlations - a
factor that correlates 0.87 with popularity *is* mostly a
popularity factor, and a factor whose best single-topic
correlation is 0.17 is *not* that topic, whatever its top items
look like. Top-item lists are included as a sanity check on the
correlations, never as a naming ceremony.

Run ``python sweep_svd.py`` for both tables on the default dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from compare_baselines import compare_models
from config import build_dataset, parse_args
from models import PopularityRecommender, SVDRecommender

DEFAULT_FACTOR_COUNTS: tuple[int, ...] = (1, 2, 5, 10, 20, 50, 100)


def validate_factor_counts(counts: tuple[int, ...]) -> tuple[int, ...]:
    """Return ``counts`` unchanged, rejecting unusable sweeps.

    A sweep needs at least two distinct positive counts: one count
    is not a sweep, a duplicate would silently rerun the same
    model, and a non-positive count is rejected by the model
    anyway - failing here gives one clear message before any
    model is fitted.
    """
    values = tuple(int(c) for c in counts)
    if len(values) < 2:
        raise ValueError(f"a sweep needs at least 2 counts, got {values}")
    if any(c < 1 for c in values):
        raise ValueError(f"factor counts must be >= 1, got {values}")
    if len(set(values)) != len(values):
        raise ValueError(f"factor counts must be distinct, got {values}")
    return values


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of two vectors; 0.0 if either is constant.

    A constant vector has no direction to correlate with, and
    returning 0.0 (no linear association) is the honest summary
    rather than the NaN ``numpy.corrcoef`` would produce.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.std() == 0.0 or b.std() == 0.0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def factor_popularity_correlations(model: SVDRecommender) -> np.ndarray:
    """Correlation of each item factor with item interaction counts.

    Entry ``j`` is the Pearson correlation between the model's
    ``item_factors_[:, j]`` and the per-item train interaction
    counts. A value near 1 (in absolute value) says that factor
    orders items essentially by how popular they are; the sign is
    arbitrary (an SVD factor and its negation are the same factor),
    so readers should compare absolute values.
    """
    counts = (model.matrix_ > 0).sum(axis=0).astype(np.float64)
    return np.array(
        [
            _correlation(model.item_factors_[:, j], counts)
            for j in range(model.item_factors_.shape[1])
        ]
    )


def factor_topic_correlations(
    model: SVDRecommender, item_topics: np.ndarray
) -> np.ndarray:
    """Correlation of each item factor with each true item topic.

    Returns an ``(n_factors, n_topics)`` array whose entry
    ``[j, t]`` is the Pearson correlation between
    ``item_factors_[:, j]`` and ``item_topics[:, t]``. This is a
    diagnostic against ground truth the fitted model never saw:
    a large absolute entry would mean a latent factor recovered
    one generator topic; uniformly small entries mean the factors
    are mixtures, which is the expected outcome (see the module
    docstring on rotation).
    """
    topics = np.asarray(item_topics, dtype=np.float64)
    if topics.ndim != 2:
        raise ValueError("item_topics must be a 2-D (n_items, n_topics) array")
    if topics.shape[0] != model.item_factors_.shape[0]:
        raise ValueError(
            f"item_topics has {topics.shape[0]} rows but the model has "
            f"{model.item_factors_.shape[0]} items"
        )
    return np.array(
        [
            [
                _correlation(model.item_factors_[:, j], topics[:, t])
                for t in range(topics.shape[1])
            ]
            for j in range(model.item_factors_.shape[1])
        ]
    )


def top_items_for_factor(
    model: SVDRecommender, factor: int, n: int = 10
) -> list[int]:
    """The ``n`` item ids with the largest loadings on ``factor``.

    A sanity check on the correlation diagnostics, not a factor
    name: if factor 0 is a popularity factor, this list should
    coincide with the popularity ordering's head, and the test
    suite pins exactly that on the default split.
    """
    if not 0 <= factor < model.item_factors_.shape[1]:
        raise ValueError(
            f"factor must be in [0, {model.item_factors_.shape[1]}), "
            f"got {factor}"
        )
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    order = np.argsort(-model.item_factors_[:, factor])
    return [int(i) for i in order[:n]]


def interpretability_table(
    train: pd.DataFrame,
    item_topics: np.ndarray,
    n_factors: int = 5,
) -> pd.DataFrame:
    """Per-factor diagnostics for one SVD fit on ``train``.

    One row per kept factor: its singular value, its share of the
    full centred matrix's energy (``s_j**2 / sum(s_all**2)``, with
    the full decomposition recomputed from the centred matrix),
    its popularity correlation, and its best single-topic
    correlation (topic index and signed value, chosen by absolute
    value). The gap between the popularity column and the topic
    column *is* the Day 16 interpretability finding.
    """
    model = SVDRecommender(n_factors=n_factors).fit(train)
    full = np.linalg.svd(model.centred_, compute_uv=False)
    total = float(np.sum(full**2))
    pop_corr = factor_popularity_correlations(model)
    topic_corr = factor_topic_correlations(model, item_topics)
    rows = []
    for j in range(model.n_factors_effective_):
        best = int(np.argmax(np.abs(topic_corr[j])))
        rows.append(
            {
                "factor": j,
                "singular_value": float(model.singular_values_[j]),
                "energy_share": (
                    float(model.singular_values_[j] ** 2 / total)
                    if total > 0
                    else 0.0
                ),
                "popularity_corr": float(pop_corr[j]),
                "best_topic": best,
                "best_topic_corr": float(topic_corr[j, best]),
                "max_abs_topic_corr": float(np.max(np.abs(topic_corr[j]))),
            }
        )
    return pd.DataFrame(rows)


def run_sweep(
    train: pd.DataFrame,
    test: pd.DataFrame,
    factor_counts: tuple[int, ...] = DEFAULT_FACTOR_COUNTS,
    k: int = 10,
) -> pd.DataFrame:
    """Fit SVD at each factor count on one shared split.

    Returns a long table with one row per factor count plus a
    single ``popularity`` row with ``n_factors`` set to 0 (it has
    no factors; 0 keeps the column numeric without inventing one).
    Each SVD row also carries ``energy`` - the share of
    centred-matrix energy its truncation retains, from
    :meth:`SVDRecommender.explained_variance_ratio` - so precision
    and reconstruction fidelity can be read side by side.
    """
    counts = validate_factor_counts(factor_counts)
    rows: list[pd.DataFrame] = []
    reference = compare_models(
        {"popularity": PopularityRecommender()}, train, test, k=k
    )
    reference.insert(0, "energy", np.nan)
    reference.insert(0, "n_factors", 0)
    reference.insert(0, "model", "popularity")
    rows.append(reference.reset_index(drop=True))
    for count in counts:
        model = SVDRecommender(n_factors=count)
        table = compare_models({"svd": model}, train, test, k=k)
        table.insert(0, "energy", model.explained_variance_ratio())
        table.insert(0, "n_factors", count)
        table.insert(0, "model", "svd")
        rows.append(table.reset_index(drop=True))
    return pd.concat(rows, ignore_index=True)


def best_factor_count(table: pd.DataFrame, metric: str = "precision@k") -> int:
    """The factor count with the best ``metric`` among the SVD rows.

    Popularity is excluded (it has no factor count to choose).
    Ties go to the smaller count: the same precision from fewer
    factors is the simpler, better-regularized model, and a sweep
    report should not recommend capacity it did not need.
    """
    swept = table[table["model"] == "svd"]
    if swept.empty:
        raise ValueError("the table has no SVD rows")
    ordered = swept.sort_values(
        [metric, "n_factors"], ascending=[False, True]
    )
    return int(ordered.iloc[0]["n_factors"])


def format_sweep(table: pd.DataFrame, k: int) -> str:
    """Render the factor-count sweep table as plain text."""
    header = (
        f"{'model':<12} {'factors':>7} {'energy':>8} {'P@' + str(k):>8} "
        f"{'R@' + str(k):>8} {'Hit@' + str(k):>8} {'Cov@' + str(k):>8}"
    )
    lines = ["SVD factor-count sweep", "----------------------", header]
    for _, row in table.iterrows():
        energy = (
            f"{row['energy']:>8.4f}" if pd.notna(row["energy"]) else f"{'-':>8}"
        )
        lines.append(
            f"{row['model']:<12} {int(row['n_factors']):>7} {energy} "
            f"{row['precision@k']:>8.4f} {row['recall@k']:>8.4f} "
            f"{row['hit_rate@k']:>8.4f} {row['coverage@k']:>8.4f}"
        )
    return "\n".join(lines)


def format_interpretability(table: pd.DataFrame) -> str:
    """Render the per-factor interpretability table as plain text."""
    header = (
        f"{'factor':>6} {'sing_val':>9} {'energy':>8} {'pop_corr':>9} "
        f"{'best_topic':>10} {'topic_corr':>10}"
    )
    lines = ["Factor interpretability (item factors)", "--------------------------------------", header]
    for _, row in table.iterrows():
        lines.append(
            f"{int(row['factor']):>6} {row['singular_value']:>9.2f} "
            f"{row['energy_share']:>8.4f} {row['popularity_corr']:>9.4f} "
            f"{int(row['best_topic']):>10} {row['best_topic_corr']:>10.4f}"
        )
    return "\n".join(lines)


def main() -> None:
    """Print the factor sweep, its best count, and factor diagnostics."""
    config = parse_args(description=__doc__)
    print(config.describe())
    _ratings, train, test, _user_prefs, item_topics = build_dataset(config)
    table = run_sweep(train, test, k=config.k)
    print(format_sweep(table, k=config.k))
    best = best_factor_count(table)
    pop = float(
        table.loc[table["model"] == "popularity", "precision@k"].iloc[0]
    )
    best_row = table[
        (table["model"] == "svd") & (table["n_factors"] == best)
    ].iloc[0]
    print(
        f"\nPopularity reference: P@{config.k} {pop:.4f} (no factors)."
    )
    print(
        f"Best SVD: n_factors={best} at P@{config.k} "
        f"{best_row['precision@k']:.4f}, energy "
        f"{best_row['energy']:.4f}, coverage {best_row['coverage@k']:.4f}."
    )
    print()
    interp = interpretability_table(train, item_topics, n_factors=5)
    print(format_interpretability(interp))
    print(
        "\nReading: factor 0's popularity correlation vs its best "
        "single-topic\ncorrelation is the interpretability verdict - "
        "the dominant latent\ndirection is popularity, and later "
        "factors are topic mixtures, not topics.\nPrecision is "
        "reported as measured, whatever the sweep's winner is."
    )


if __name__ == "__main__":
    main()
