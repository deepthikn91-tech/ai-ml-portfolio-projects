"""Content-based comparison (Day 4).

Day 3 fixed the non-personalized reference table before any
personalized model existed. Day 4 asks the obvious next question:
does the first personalized model - content-based matching of user
profiles to item topic vectors - actually beat that reference?

This script reuses the Day 3 harness unchanged (same split, same
metrics, same K), so its numbers are directly comparable with the
Day 3 snapshot in the README. The content-based model is fitted with
the generator's item topic vectors, which is legitimate here: topic
vectors stand in for catalog metadata (tags / descriptions), not for
the held-out interactions being predicted.

The answer on the default dataset is no - and the script includes
the diagnostic that shows why. ``oracle_prefs`` scores items with
the generator's *true* user preference vectors, which no real model
can do; it is a ceiling probe, not a model. Even the oracle lands
far below popularity, because held-out interactions were sampled
with a popularity bias that topic vectors carry no information
about, and the topic mixes themselves are dense Dirichlet draws
whose affinity spread (std ~0.03) is small next to the rating noise.
Content-based still does the thing it promises - it personalizes:
coverage jumps from popularity's 0.10 to 0.85 of the catalog. The
fix is not a better profile estimator, it is blending the topic
signal with popularity / collaborative signals, which is exactly
what Week 3's blending stage is for.

Run ``python compare_content.py`` for the table on the default
dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from compare_baselines import compare_models, default_baselines, format_table
from config import build_dataset, parse_args
from models import BaseRecommender, ContentBasedRecommender


class OraclePrefsRecommender(BaseRecommender):
    """Ceiling probe: score with the generator's true user preferences.

    Uses ground truth no fitted model can access, purely to separate
    "the profile estimator is weak" from "the topic signal itself is
    weak on this data". Never a deployable model.
    """

    def __init__(self, user_prefs: np.ndarray, item_topics: np.ndarray) -> None:
        """Store the ground-truth preferences and topics (probe only)."""
        self.user_prefs = np.asarray(user_prefs, dtype=np.float64)
        self.item_topics = np.asarray(item_topics, dtype=np.float64)

    def score(self, user: int) -> np.ndarray:
        """Score items with the user's true preference vector."""
        return self.item_topics @ self.user_prefs[user]


def main() -> None:
    """Print content-based vs baselines plus the oracle ceiling probe."""
    config = parse_args(description=__doc__)
    print(config.describe())
    _ratings, train, test, user_prefs, item_topics = build_dataset(config)
    models = default_baselines()
    models["content_based"] = ContentBasedRecommender(item_topics)
    models["oracle_prefs"] = OraclePrefsRecommender(user_prefs, item_topics)
    table = compare_models(models, train, test, k=config.k)
    print(format_table(table, k=config.k))
    pop = table.loc["popularity", "precision@k"]
    cb = table.loc["content_based", "precision@k"]
    oracle = table.loc["oracle_prefs", "precision@k"]
    cov_pop = table.loc["popularity", "coverage@k"]
    cov_cb = table.loc["content_based", "coverage@k"]
    print(
        f"\nReading: content-based P@{config.k} {cb:.4f} vs popularity {pop:.4f}, "
        f"and even the\noracle with the true preference vectors reaches "
        f"only {oracle:.4f} - the topic\nsignal alone cannot beat "
        f"popularity on this generator. What content-based\ndoes deliver "
        f"is personalization: coverage {cov_cb:.4f} vs popularity's "
        f"{cov_pop:.4f}.\nBlending the two signals is Week 3's job."
    )


if __name__ == "__main__":
    main()
