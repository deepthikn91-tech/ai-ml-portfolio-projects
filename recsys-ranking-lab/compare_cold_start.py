"""Cold-start comparison (Day 5).

Simulates cold users honestly: pick a sample of users, keep only the
first ``m`` of their train interactions (m = 0, 1, 3, 5), and evaluate
against the *same* held-out test set as Days 3-4. Three strategies
compete at every warmth level:

* ``popularity`` - the non-personalised fallback on its own,
* ``content_raw`` - the Day 4 content model trusted fully, however
  thin the history is,
* ``cold_start`` - Day 5's confidence-blended wrapper around the
  content model (popularity at m = 0, mostly content by m = 5+).

The question is not whether blending wins everywhere - for a
sampled user at m = 0 it *is* popularity by construction - but
whether it avoids the raw model's thin-history losses without
giving up its coverage gains. Metrics are computed over all test
users (the unsampled majority stays warm), so the warmth effect is
diluted by design and rows are comparable across strategies, not
across warmth levels in absolute terms.
The script also reports how many catalog items are cold (zero train
interactions) on the default split, which is the new-item side of
the same problem.

Run ``python compare_cold_start.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cold_start import ColdStartRecommender
from compare_baselines import compare_models
from config import build_dataset, parse_args
from models import ContentBasedRecommender, PopularityRecommender

WARMTH_LEVELS = (0, 1, 3, 5)
SAMPLE_USERS = 100


def truncate_train(
    train: pd.DataFrame, users: list[int], keep: int, seed: int = 11
) -> pd.DataFrame:
    """Keep only the first ``keep`` train rows for each sampled user."""
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    sampled = set(users)
    for user, group in train.groupby("user"):
        if int(user) in sampled and len(group) > keep:
            idx = rng.permutation(group.index.to_numpy())[:keep]
            parts.append(group.loc[idx])
        else:
            parts.append(group)
    return pd.concat(parts).reset_index(drop=True)


def main() -> None:
    """Print the cold-start warmth simulation table for a config."""
    config = parse_args(description=__doc__)
    print(config.describe())
    _ratings, train, test, _user_prefs, item_topics = build_dataset(config)
    users = sorted(test["user"].unique().tolist())[:SAMPLE_USERS]
    cold_items = int(((train.groupby("item").size().reindex(range(item_topics.shape[0]), fill_value=0)) == 0).sum())
    print(f"Cold items on the default split: {cold_items} of {item_topics.shape[0]} items have zero train interactions.\n")
    rows = []
    for keep in WARMTH_LEVELS:
        truncated = truncate_train(train, users, keep)
        models = {
            "popularity": PopularityRecommender(),
            "content_raw": ContentBasedRecommender(item_topics),
            "cold_start": ColdStartRecommender(
                ContentBasedRecommender(item_topics), item_topics=item_topics
            ),
        }
        table = compare_models(models, truncated, test, k=config.k)
        # compare_models evaluates every test user; sampled users are
        # the ones whose warmth was simulated, and all strategies face
        # the same truncated train, so rows stay comparable.
        for name, row in table.iterrows():
            rows.append(
                {
                    "keep": keep,
                    "model": name,
                    f"precision@{config.k}": row["precision@k"],
                    f"recall@{config.k}": row["recall@k"],
                    f"coverage@{config.k}": row["coverage@k"],
                }
            )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(
        "\nReading: for sampled users at keep=0 the wrapper is popularity\n"
        "by construction; check whether blending protects precision\n"
        "at keep=1-5 while keeping most of the content model's coverage."
    )


if __name__ == "__main__":
    main()
