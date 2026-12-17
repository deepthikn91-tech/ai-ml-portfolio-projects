"""Recommendation models with a shared interface.

Every model implements:

* ``fit(train)`` - learn from a ratings DataFrame (columns user/item/rating),
* ``score(user)`` - return a score for every item as a 1-D numpy array,
* ``recommend(user, n)`` - return the top-n item ids, excluding items the
  user already interacted with in train.

Day 1 ships the shared base class and the popularity baseline. Day 3
adds the random and most-recent baselines, so Week 1 has a complete
reference set before any personalized model arrives. Planned additions
(see the 30-day roadmap in README.md): user/item kNN collaborative
filtering in Week 2, SVD matrix factorization in Week 3.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class BaseRecommender:
    """Shared bookkeeping: user-item matrix and seen-item exclusion."""

    def fit(self, train: pd.DataFrame) -> "BaseRecommender":
        self.n_users = int(train["user"].max()) + 1
        self.n_items = int(train["item"].max()) + 1
        self.seen_: dict[int, set[int]] = (
            train.groupby("user")["item"].apply(set).to_dict()
        )
        self.matrix_ = np.zeros((self.n_users, self.n_items), dtype=np.float64)
        self.matrix_[train["user"].to_numpy(), train["item"].to_numpy()] = (
            train["rating"].to_numpy(dtype=np.float64)
        )
        return self

    def score(self, user: int) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def recommend(self, user: int, n: int = 10) -> list[int]:
        scores = self.score(user).copy()
        seen = self.seen_.get(user, set())
        if seen:
            scores[list(seen)] = -np.inf
        top = np.argpartition(-scores, kth=min(n, self.n_items - 1))[:n]
        return [int(i) for i in top[np.argsort(-scores[top])]]


class PopularityRecommender(BaseRecommender):
    """Non-personalized baseline: Bayesian-smoothed popularity.

    Each item's score blends its mean rating with its interaction count,
    shrinking low-count items toward a neutral 3.0 so a single 5-star
    rating cannot outrank a broadly liked item. The same list is served
    to every user (minus their seen items), which makes it the reference
    point every personalized model has to beat.
    """

    def fit(self, train: pd.DataFrame) -> "PopularityRecommender":
        super().fit(train)
        counts = (self.matrix_ > 0).sum(axis=0)
        means = np.divide(
            self.matrix_.sum(axis=0),
            counts,
            out=np.zeros(self.n_items),
            where=counts > 0,
        )
        smoothed = (means * counts + 3.0 * 5.0) / (counts + 5.0)
        self.popularity_ = smoothed * np.log1p(counts)
        return self

    def score(self, user: int) -> np.ndarray:
        return self.popularity_.copy()


class RandomRecommender(BaseRecommender):
    """Non-personalized floor: uniformly random item scores.

    Scores are drawn once in ``fit`` from a seeded generator, so every
    user gets the same random ordering (minus their seen items) and a
    run is fully reproducible for a fixed ``seed``. This is the floor
    every other model must clear: a personalized model that cannot beat
    random ordering has learned nothing, however good its numbers look
    in isolation. A different ``seed`` gives a different ordering, which
    is also a cheap sanity check that the harness is not accidentally
    scoring a fixed item order.
    """

    def __init__(self, seed: int = 13) -> None:
        self.seed = seed

    def fit(self, train: pd.DataFrame) -> "RandomRecommender":
        super().fit(train)
        rng = np.random.default_rng(self.seed)
        self.scores_ = rng.random(self.n_items)
        return self

    def score(self, user: int) -> np.ndarray:
        return self.scores_.copy()


class MostRecentRecommender(BaseRecommender):
    """Non-personalized baseline: rank items by recency in the train stream.

    The synthetic generator emits no timestamp column (its schema is
    pinned by the Day 2 tests), so recency is defined honestly from
    what the data does carry: the row order of the train frame is the
    order interactions arrive in. An item's score is the position of
    its *last* appearance in that stream, normalised to [0, 1]; items
    that never appear score 0. The same list is served to every user
    (minus seen items).

    This mirrors the "newest first" rail many products ship, and it is
    a deliberately hard reference on this dataset: interaction order
    carries no preference signal here (sampling order is arbitrary), so
    a model that merely chases recency should land near random. If it
    ever beats popularity, that is a finding about the data pipeline,
    not about user taste.
    """

    def fit(self, train: pd.DataFrame) -> "MostRecentRecommender":
        super().fit(train)
        scores = np.zeros(self.n_items, dtype=np.float64)
        if len(train):
            positions = np.arange(len(train), dtype=np.float64)
            # Later rows overwrite earlier ones, leaving the last-seen
            # position for each item.
            scores[train["item"].to_numpy()] = positions
            scores /= positions[-1] if positions[-1] > 0 else 1.0
        self.recency_ = scores
        return self

    def score(self, user: int) -> np.ndarray:
        return self.recency_.copy()
