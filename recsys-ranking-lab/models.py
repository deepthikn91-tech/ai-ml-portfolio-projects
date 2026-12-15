"""Recommendation models with a shared interface.

Every model implements:

* ``fit(train)`` - learn from a ratings DataFrame (columns user/item/rating),
* ``score(user)`` - return a score for every item as a 1-D numpy array,
* ``recommend(user, n)`` - return the top-n item ids, excluding items the
  user already interacted with in train.

Day 1 ships the shared base class and the popularity baseline. Planned
additions (see the 30-day roadmap in README.md): user/item kNN
collaborative filtering in Week 2, SVD matrix factorization in Week 3.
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
