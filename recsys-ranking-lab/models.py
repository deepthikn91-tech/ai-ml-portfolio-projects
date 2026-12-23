"""Recommendation models with a shared interface.

Every model implements:

* ``fit(train)`` - learn from a ratings DataFrame (columns user/item/rating),
* ``score(user)`` - return a score for every item as a 1-D numpy array,
* ``recommend(user, n)`` - return the top-n item ids, excluding items the
  user already interacted with in train.

Day 1 ships the shared base class and the popularity baseline. Day 3
adds the random and most-recent baselines, so Week 1 has a complete
reference set before any personalized model arrives. Day 4 adds the
first personalized model, the content-based recommender. Day 5's
cold-start handling lives in ``cold_start.py`` (a wrapper around the
models here, not another model). Planned additions (see the 30-day
roadmap in README.md): user/item kNN collaborative filtering in
Week 2, SVD matrix factorization in Week 3.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class BaseRecommender:
    """Shared bookkeeping: user-item matrix and seen-item exclusion."""

    def fit(self, train: pd.DataFrame) -> "BaseRecommender":
        """Build the dense user-item matrix and per-user seen sets."""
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
        """Return a score for every item for ``user`` (subclasses implement)."""
        raise NotImplementedError

    def recommend(self, user: int, n: int = 10) -> list[int]:
        """Top-n items by score, excluding items the user saw in train."""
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
        """Fit the Bayesian-smoothed popularity scores (see class docstring)."""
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
        """Return the global popularity ordering (same for every user)."""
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
        """Store the seed; the scores themselves are drawn in ``fit``."""
        self.seed = seed

    def fit(self, train: pd.DataFrame) -> "RandomRecommender":
        """Draw the seeded random score vector shared by every user."""
        super().fit(train)
        rng = np.random.default_rng(self.seed)
        self.scores_ = rng.random(self.n_items)
        return self

    def score(self, user: int) -> np.ndarray:
        """Return the seeded random ordering (same for every user)."""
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
        """Score each item by the position of its last train appearance."""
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
        """Return the recency ordering (same for every user)."""
        return self.recency_.copy()


class ContentBasedRecommender(BaseRecommender):
    """Personalized model (Day 4): match user profiles to item topics.

    This is the project's first personalized model. It uses the item
    topic vectors produced by the generator in ``data.py`` (in a real
    catalog these would come from tags, descriptions, or metadata
    features) and builds one profile per user:

    * centre each rating on that user's own mean, so a generous rater
      and a harsh rater produce comparable profiles and low ratings
      actively push the profile *away* from an item's topics,
    * take the rating-weighted sum of the topic vectors of the items
      the user interacted with, then L2-normalise it.

    An item's score is the dot product of the user's profile with the
    item's topic vector (topic vectors are L1-normalised by the
    generator, so the dot product is a cosine-like affinity on a
    comparable scale across items). Because the generator's ground
    truth affinity *is* ``user_prefs @ item_topics.T`` plus a
    popularity bias the topics cannot see, Day 4 measures both how
    well profiles recover preferences and where the topic-only
    ceiling sits - see the Day 4 snapshot in the README for the
    (negative, and informative) result.

    Two honest limits, both revisited later in the roadmap:

    * a user with no train interactions (or whose centred ratings
      cancel out) has no profile direction; ``score`` falls back to
      the Bayesian-smoothed popularity ordering for that user. Proper
      cold-start handling is Day 5's job - this fallback only keeps
      the interface total.
    * the model can only recommend inside the topic space it is
      given: it never discovers a taste the features do not express,
      which is the classic content-based filter-bubble limitation
      that collaborative filtering (Week 2) is meant to complement.
    """

    def __init__(self, item_topics: np.ndarray) -> None:
        """Validate and store the (n_items, n_topics) topic matrix."""
        topics = np.asarray(item_topics, dtype=np.float64)
        if topics.ndim != 2:
            raise ValueError("item_topics must be a 2-D (n_items, n_topics) array")
        if not np.isfinite(topics).all():
            raise ValueError("item_topics must contain only finite values")
        self.item_topics = topics

    def fit(self, train: pd.DataFrame) -> "ContentBasedRecommender":
        """Build mean-centred, L2-normalised user profiles from train."""
        super().fit(train)
        if self.item_topics.shape[0] < self.n_items:
            raise ValueError(
                f"item_topics has {self.item_topics.shape[0]} rows but the "
                f"train frame references item id {self.n_items - 1}"
            )
        if self.item_topics.shape[0] > self.n_items:
            # The catalog can hold items nobody interacted with in
            # train; widen the matrix so they stay recommendable.
            extra = self.item_topics.shape[0] - self.n_items
            self.matrix_ = np.pad(self.matrix_, ((0, 0), (0, extra)))
            self.n_items = self.item_topics.shape[0]
        n_topics = self.item_topics.shape[1]
        profiles = np.zeros((self.n_users, n_topics), dtype=np.float64)
        for user, group in train.groupby("user"):
            weights = group["rating"].to_numpy(dtype=np.float64)
            weights = weights - weights.mean()
            vectors = self.item_topics[group["item"].to_numpy()]
            profiles[int(user)] = weights @ vectors
        norms = np.linalg.norm(profiles, axis=1, keepdims=True)
        self.profiles_ = np.divide(
            profiles, norms, out=np.zeros_like(profiles), where=norms > 0
        )
        self.has_profile_ = (norms.ravel() > 0)
        # Popularity fallback for profile-less users (see class docstring).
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
        """Profile-topic dot product; popularity fallback if no profile."""
        if 0 <= user < self.n_users and self.has_profile_[user]:
            return self.item_topics @ self.profiles_[user]
        return self.popularity_.copy()
