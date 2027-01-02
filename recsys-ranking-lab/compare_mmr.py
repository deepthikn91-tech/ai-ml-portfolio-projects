"""MMR diversification comparison (Day 19): the precision/diversity trade.

Day 19 applies Maximal Marginal Relevance re-ranking (the
machinery lives in ``diversify.py``) to the ranker Week 3 has
been building toward: the Day 17 equal-weights blend of all four
components. Popularity is carried as a second base, so the table
can separate "what MMR does to a personalized blend" from "what
MMR does to the reference every model is judged against".

The lambda values are fixed and pre-stated - 1.0 (the pure
relevance control, which must reproduce its base exactly), 0.7,
0.5, 0.3, and 0.0 (the pure-diversity diagnostic extreme) - not
searched against this test split, for the same reason Day 17's
presets and Day 18's grid discipline exist: a lambda picked by
scanning the test split would be a tuned claim wearing a
sweep's clothes. The sweep is run from a candidate pool of 50
for a list of 10.

Every row reports Precision@K / Recall@K / hit rate / coverage
from the shared harness **plus** mean intra-list diversity
(ILD@K, mean pairwise 1 - topic-cosine over each list), so the
trade is visible in one table: whatever precision the lower
lambdas spend, and whatever diversity and coverage they buy
with it, is printed, not summarised away.

Run ``python compare_mmr.py`` for the table on the default
dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from compare_baselines import compare_models, format_table
from compare_blending import BLEND_PRESETS, blend_components
from config import build_dataset, parse_args
from diversify import MMRReranker, evaluate_diversity, topic_similarity
from models import BaseRecommender, PopularityRecommender
from ranking import BlendedRecommender

MMR_LAMBDAS: tuple[float, ...] = (1.0, 0.7, 0.5, 0.3, 0.0)
CANDIDATE_POOL = 50


def mmr_models(item_topics: np.ndarray) -> dict[str, BaseRecommender]:
    """Base rankers plus their MMR re-rankings at the fixed lambdas.

    Each MMR row wraps a *fresh* base instance: the wrapper fits
    the base it owns, so no fitted state is shared between rows
    and every row is an independent fit on the same train frame,
    exactly as the harness treats single models.
    """
    models: dict[str, BaseRecommender] = {
        "popularity": PopularityRecommender(),
        "blend_equal_all": BlendedRecommender(
            blend_components(), weights=BLEND_PRESETS["blend_equal_all"]
        ),
    }
    for lam in MMR_LAMBDAS:
        tag = f"{lam:.1f}".replace(".", "p")
        models[f"mmr_blend_l{tag}"] = MMRReranker(
            BlendedRecommender(
                blend_components(), weights=BLEND_PRESETS["blend_equal_all"]
            ),
            item_topics,
            lambda_=lam,
            candidate_pool=CANDIDATE_POOL,
        )
    for lam in (1.0, 0.5, 0.0):
        tag = f"{lam:.1f}".replace(".", "p")
        models[f"mmr_pop_l{tag}"] = MMRReranker(
            PopularityRecommender(),
            item_topics,
            lambda_=lam,
            candidate_pool=CANDIDATE_POOL,
        )
    return models


def compare_mmr(
    train: pd.DataFrame,
    test: pd.DataFrame,
    item_topics: np.ndarray,
    k: int = 10,
) -> pd.DataFrame:
    """Ranking metrics plus ILD@K for every base and MMR row.

    The ranking half comes from the shared harness (which fits
    each model); diversity is then measured on the fitted models
    the harness already fitted - ``compare_models`` fits in
    place - so both halves describe the same fitted state.
    """
    models = mmr_models(item_topics)
    table = compare_models(models, train, test, k=k)
    similarity = topic_similarity(item_topics)
    ild = {
        name: evaluate_diversity(model, test, similarity, k=k)["ild@k"]
        for name, model in models.items()
    }
    table["ild@k"] = pd.Series(ild)
    return table


def format_mmr_table(table: pd.DataFrame, k: int) -> str:
    """Render the ranking table with the ILD column appended."""
    base = format_table(table, k=k)
    lines = base.splitlines()
    lines[2] += f" {'ILD@' + str(k):>8}"
    for idx, (name, row) in enumerate(table.iterrows()):
        lines[3 + idx] += f" {float(row['ild@k']):>8.4f}"
    return "\n".join(lines)


def best_tradeoff(table: pd.DataFrame) -> str:
    """Name of the MMR-blend row with the highest ILD among near-best rows.

    "Near-best" is defined before the table is read, not after:
    an MMR row counts if its Precision@K is within one hit per
    user-list on average (0.01 at K = 10 over these users, i.e.
    a tenth of a hit per list) of the undiversified blend's.
    Among those rows the highest ILD wins. If no MMR row is
    near-best, the empty string is returned and the caller
    reports that plainly - a trade that costs more than the
    pre-stated budget is not relabelled a good trade.
    """
    base = float(table.loc["blend_equal_all", "precision@k"])
    mmr = table[table.index.str.startswith("mmr_blend_")]
    near = mmr[mmr["precision@k"] >= base - 0.01]
    if near.empty:
        return ""
    return str(near["ild@k"].idxmax())


def main() -> None:
    """Print base rankers and their MMR re-rankings on the shared split."""
    config = parse_args(description=__doc__)
    print(config.describe())
    _ratings, train, test, _user_prefs, item_topics = build_dataset(config)
    table = compare_mmr(train, test, item_topics, k=config.k)
    print(format_mmr_table(table, k=config.k))
    blend = float(table.loc["blend_equal_all", "precision@k"])
    blend_ild = float(table.loc["blend_equal_all", "ild@k"])
    mid = float(table.loc["mmr_blend_l0p5", "precision@k"])
    mid_ild = float(table.loc["mmr_blend_l0p5", "ild@k"])
    mid_cov = float(table.loc["mmr_blend_l0p5", "coverage@k"])
    blend_cov = float(table.loc["blend_equal_all", "coverage@k"])
    tradeoff = best_tradeoff(table)
    print(
        f"\nReading: the undiversified blend scores P@{config.k} "
        f"{blend:.4f} at ILD {blend_ild:.4f} and coverage "
        f"{blend_cov:.4f}.\nAt lambda 0.5 its MMR re-ranking scores "
        f"{mid:.4f} at ILD {mid_ild:.4f} and coverage {mid_cov:.4f} - "
        "that pair of\ndifferences is the measured price and product "
        "of diversification on this\ngenerator. The lambda 1.0 row "
        "must match its base exactly (it is the\ncontrol); lambda "
        "0.0 is the diagnostic extreme, not a recommendation."
    )
    if tradeoff:
        print(f"Best pre-stated-budget trade in the sweep: {tradeoff}.")
    else:
        print(
            "No MMR row stays within the pre-stated precision budget "
            "(0.01 of the\nblend) - on this data diversification costs "
            "more than that budget at every\nlambda swept."
        )


if __name__ == "__main__":
    main()
