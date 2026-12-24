"""Similarity-variant comparison for item-kNN (Day 10).

Day 9's item-based kNN with plain cosine landed at the random floor
(P@10 0.0357): with all-positive ratings, uncentred item-item cosines
are high for almost every pair, so the weighted-average score
collapses toward each user's mean. Day 10 tests the fix Day 9 pointed
to - centring - in its two standard forms, on the same Day 3 harness
(same split, same metrics, same K) as every earlier snapshot:

* ``item_cosine`` - Day 9's model, unchanged (raw rating vectors),
* ``item_pearson`` - cosine over item-mean-centred vectors,
* ``item_adjusted`` - adjusted cosine: cosine over user-mean-centred
  vectors (Sarwar et al., 2001).

Both centred variants keep signed similarities and sparsify by
absolute value; see ``ItemKNNRecommender`` for the exact definitions,
including the vectorised-norm simplification. Popularity and user-kNN
are included so the table reads against the two references that
matter: the baseline to beat and the other collaborative axis.

Run ``python compare_similarity.py`` for the table on the default dataset.
"""

from __future__ import annotations

from compare_baselines import compare_models, format_table
from config import build_dataset, parse_args
from models import ItemKNNRecommender, PopularityRecommender, UserKNNRecommender


def main() -> None:
    """Print item-kNN similarity variants vs the references on one split."""
    config = parse_args(description=__doc__)
    print(config.describe())
    _ratings, train, test, _user_prefs, _item_topics = build_dataset(config)
    models = {
        "popularity": PopularityRecommender(),
        "user_knn": UserKNNRecommender(n_neighbors=20),
        "item_cosine": ItemKNNRecommender(n_neighbors=20, similarity="cosine"),
        "item_pearson": ItemKNNRecommender(n_neighbors=20, similarity="pearson"),
        "item_adjusted": ItemKNNRecommender(
            n_neighbors=20, similarity="adjusted_cosine"
        ),
    }
    table = compare_models(models, train, test, k=config.k)
    print(format_table(table, k=config.k))
    pop = table.loc["popularity", "precision@k"]
    cosine = table.loc["item_cosine", "precision@k"]
    pearson = table.loc["item_pearson", "precision@k"]
    adjusted = table.loc["item_adjusted", "precision@k"]
    print(
        f"\nReading: plain cosine P@{config.k} {cosine:.4f}; centring by item "
        f"mean (Pearson)\ngives {pearson:.4f} and centring by user mean "
        f"(adjusted cosine) gives {adjusted:.4f},\nagainst popularity "
        f"{pop:.4f} on the same split. Either way the numbers are\nreported "
        "as measured; Day 11 sweeps the neighbourhood size."
    )


if __name__ == "__main__":
    main()
