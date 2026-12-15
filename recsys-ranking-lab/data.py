"""Synthetic user-item interaction data with known preference structure.

The generator builds a small recommendation problem from scratch so the
project runs anywhere with no dataset downloads:

* every user has a latent preference vector over ``n_topics`` topics
  (sampled from a Dirichlet distribution),
* every item has a topic mix (also Dirichlet) plus a popularity weight
  drawn from a Zipf-like distribution, so a few items are broadly popular
  while most live in the long tail,
* a user's affinity for an item is the dot product of their preference
  vector with the item's topic mix, plus a popularity bias and noise.

Interactions are sampled per user with probability proportional to
``exp(affinity)``, and each interaction gets a 1-5 rating derived from the
same affinity. Because the ground-truth preference structure is known, the
evaluation in ``evaluate.py`` measures how well each model recovers it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_interactions(
    n_users: int = 300,
    n_items: int = 200,
    n_topics: int = 12,
    interactions_per_user: int = 30,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Generate a ratings DataFrame plus the latent ground-truth factors.

    Returns
    -------
    ratings:
        DataFrame with columns ``user``, ``item``, ``rating`` (1-5).
    user_prefs:
        ``(n_users, n_topics)`` latent preference vectors.
    item_topics:
        ``(n_items, n_topics)`` latent item topic mixes.
    """
    rng = np.random.default_rng(seed)

    user_prefs = rng.dirichlet(alpha=np.full(n_topics, 0.6), size=n_users)
    item_topics = rng.dirichlet(alpha=np.full(n_topics, 0.8), size=n_items)

    # Zipf-like popularity: item 0 most popular, long tail after that.
    ranks = np.arange(1, n_items + 1)
    popularity = 1.0 / np.power(ranks, 0.9)
    rng.shuffle(popularity)
    popularity /= popularity.sum()

    # Ground-truth affinity in roughly [0, 1.6].
    affinity = user_prefs @ item_topics.T  # (n_users, n_items)
    affinity += 0.35 * np.log1p(popularity * n_items)[None, :]
    affinity += rng.normal(0.0, 0.08, size=affinity.shape)

    rows: list[tuple[int, int, int]] = []
    for user in range(n_users):
        weights = np.exp(2.2 * affinity[user])
        weights /= weights.sum()
        chosen = rng.choice(
            n_items,
            size=min(interactions_per_user, n_items),
            replace=False,
            p=weights,
        )
        for item in chosen:
            raw = 1.0 + 4.0 * (affinity[user, item] - affinity.min()) / (
                affinity.max() - affinity.min()
            )
            rating = int(np.clip(round(raw + rng.normal(0, 0.5)), 1, 5))
            rows.append((user, int(item), rating))

    ratings = pd.DataFrame(rows, columns=["user", "item", "rating"])
    return ratings, user_prefs, item_topics


def train_test_split(
    ratings: pd.DataFrame,
    test_fraction: float = 0.2,
    seed: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out a random fraction of each user's interactions as test data.

    Every user keeps at least one interaction in train and, when they have
    at least five interactions, at least one in test.
    """
    rng = np.random.default_rng(seed)
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, group in ratings.groupby("user"):
        shuffled = group.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
        n_test = int(round(len(shuffled) * test_fraction))
        if len(shuffled) >= 5:
            n_test = max(1, min(n_test, len(shuffled) - 1))
        else:
            n_test = 0
        test_parts.append(shuffled.iloc[:n_test])
        train_parts.append(shuffled.iloc[n_test:])

    train = pd.concat(train_parts).reset_index(drop=True)
    test = pd.concat(test_parts).reset_index(drop=True)
    return train, test
