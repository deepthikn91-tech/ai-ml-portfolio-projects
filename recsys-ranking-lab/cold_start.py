"""Cold-start handling (Day 5): new users and new items.

Every model so far assumes the user and the item already have a
history. Production recommenders spend much of their life violating
that assumption:

* a **new user** has rated nothing, so there is no profile, no
  neighbourhood and no latent factor to score with;
* a **sparse user** has rated one or two things, so a profile exists
  but is mostly noise - trusting it fully is worse than falling back;
* a **new item** has no interactions, so popularity gives it zero and
  collaborative models cannot place it at all, however good it is.

Day 5 makes the fallbacks explicit instead of accidental:

1. **Confidence blending for users.** A user's personalised scores
   are blended with the Bayesian-smoothed popularity ordering using
   a confidence weight ``n / (n + prior_strength)`` from their train
   interaction count ``n``: 0 interactions -> pure popularity,
   5 interactions (at the default strength) -> 50/50, and the weight
   tends to 1 as history grows. Scores are min-max normalised before
   blending so the two models' different scales cannot decide the
   blend by accident.
2. **Content placement for new items.** An item with zero train
   interactions gets no popularity signal; when item topic vectors
   are available its score for a user comes from the content-based
   profile instead, blended into the popularity scale. Without topic
   vectors a cold item receives the smoothed prior (the neutral 3.0
   shrink target), never a hard zero that would bury it forever -
   the explore/exploit debt is stated, not hidden.
3. **Onboarding profiles.** ``profile_from_seed_ratings`` builds a
   content profile from the handful of items a new user rates during
   sign-up, so the very first personalised list can already differ
   between users - the standard "pick a few things you like" flow.

This is a personal portfolio project; the strategies are the classic
textbook ones, implemented from scratch with numpy/pandas only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from models import BaseRecommender, ContentBasedRecommender, PopularityRecommender


def confidence_weight(n_interactions: int, prior_strength: float = 5.0) -> float:
    """How much to trust a personalised model given a history length.

    ``n / (n + prior_strength)``: 0 at no history, 0.5 when the
    history equals ``prior_strength``, approaching 1 thereafter.
    """
    if n_interactions < 0:
        raise ValueError("n_interactions must be >= 0")
    if prior_strength <= 0:
        raise ValueError("prior_strength must be > 0")
    return n_interactions / (n_interactions + prior_strength)


def _minmax(scores: np.ndarray) -> np.ndarray:
    """Scale finite scores to [0, 1]; constant vectors become zeros."""
    out = np.asarray(scores, dtype=np.float64).copy()
    finite = np.isfinite(out)
    if not finite.any():
        return np.zeros_like(out)
    lo, hi = out[finite].min(), out[finite].max()
    if hi <= lo:
        return np.zeros_like(out)
    out[finite] = (out[finite] - lo) / (hi - lo)
    out[~finite] = 0.0
    return out


def blend_scores(
    personal: np.ndarray, fallback: np.ndarray, weight: float
) -> np.ndarray:
    """Blend two score vectors after min-max normalising each.

    ``weight`` is the trust placed in ``personal`` (see
    ``confidence_weight``); 0 returns the fallback ordering, 1 the
    personalised ordering.
    """
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be in [0, 1]")
    return weight * _minmax(personal) + (1.0 - weight) * _minmax(fallback)


def profile_from_seed_ratings(
    seed_ratings: dict[int, float], item_topics: np.ndarray
) -> np.ndarray:
    """Build an L2-normalised content profile from onboarding ratings.

    Ratings are mean-centred exactly as in
    ``ContentBasedRecommender`` (Day 4), so rating one item 5 and
    another 1 points the profile toward the first item's topics and
    away from the second's. Flat or empty seed sets return a zero
    vector - the caller should fall back to popularity for them.
    """
    topics = np.asarray(item_topics, dtype=np.float64)
    if topics.ndim != 2:
        raise ValueError("item_topics must be a 2-D (n_items, n_topics) array")
    if not seed_ratings:
        return np.zeros(topics.shape[1], dtype=np.float64)
    items = np.array(sorted(seed_ratings), dtype=int)
    if items.min() < 0 or items.max() >= topics.shape[0]:
        raise ValueError("seed item id outside the topic catalog")
    weights = np.array([seed_ratings[int(i)] for i in items], dtype=np.float64)
    weights = weights - weights.mean()
    profile = weights @ topics[items]
    norm = np.linalg.norm(profile)
    return profile / norm if norm > 0 else np.zeros_like(profile)


class ColdStartRecommender(BaseRecommender):
    """Wrap a personalised model with explicit cold-start fallbacks.

    Parameters
    ----------
    base_model:
        Any fitted-interface model from ``models.py`` (its ``fit`` is
        called on the same train frame). Its scores are trusted in
        proportion to each user's history length.
    item_topics:
        Optional ``(n_items, n_topics)`` catalog vectors. When given,
        zero-interaction items are scored by content affinity for
        users who have a profile; when omitted they receive the
        smoothed popularity prior instead of zero.
    prior_strength:
        History length at which personalised and popularity scores
        are weighted equally (see ``confidence_weight``).
    """

    def __init__(
        self,
        base_model: BaseRecommender,
        item_topics: np.ndarray | None = None,
        prior_strength: float = 5.0,
    ) -> None:
        """Store the base model, optional topics and prior strength."""
        if prior_strength <= 0:
            raise ValueError("prior_strength must be > 0")
        self.base_model = base_model
        self.item_topics = (
            None if item_topics is None else np.asarray(item_topics, dtype=np.float64)
        )
        self.prior_strength = float(prior_strength)

    def fit(self, train: pd.DataFrame) -> "ColdStartRecommender":
        """Fit the base model and popularity, align catalog widths, and
        record per-user counts and the cold-item set.
        """
        super().fit(train)
        self.base_model.fit(train)
        self._popularity = PopularityRecommender().fit(train)
        # Align widths: a content base model may widen the catalog
        # beyond the train items (Day 4), so score vectors are padded
        # to the widest catalog any component knows about.
        self.n_items = max(
            self.n_items,
            getattr(self.base_model, "n_items", self.n_items),
            self._popularity.n_items,
            0 if self.item_topics is None else self.item_topics.shape[0],
        )
        counts = np.zeros(self.n_items, dtype=np.int64)
        seen_counts = (self.matrix_ > 0).sum(axis=0)
        counts[: len(seen_counts)] = seen_counts
        self.item_counts_ = counts
        self.cold_items_ = set(int(i) for i in np.flatnonzero(counts == 0))
        self.user_counts_ = {
            int(u): len(items) for u, items in self.seen_.items()
        }
        if self.item_topics is not None:
            self._content = ContentBasedRecommender(self.item_topics).fit(train)
        return self

    def _pad(self, scores: np.ndarray) -> np.ndarray:
        """Pad or truncate a score vector to the widest known catalog."""
        if len(scores) >= self.n_items:
            return np.asarray(scores, dtype=np.float64)[: self.n_items]
        return np.pad(np.asarray(scores, dtype=np.float64), (0, self.n_items - len(scores)))

    def is_cold_user(self, user: int) -> bool:
        """True when the user has no train interactions at all."""
        return self.user_counts_.get(int(user), 0) == 0

    def is_cold_item(self, item: int) -> bool:
        """True when the item has no train interactions at all."""
        return int(item) in self.cold_items_

    def score(self, user: int) -> np.ndarray:
        """Confidence-blended scores with cold items placed explicitly."""
        popularity = self._pad(self._popularity.score(user))
        n = self.user_counts_.get(int(user), 0)
        if n == 0:
            scores = popularity.copy()
        else:
            personal = self._pad(self.base_model.score(user))
            weight = confidence_weight(n, self.prior_strength)
            scores = blend_scores(personal, popularity, weight)
        if self.cold_items_:
            scores = self._place_cold_items(user, scores, popularity)
        return scores

    def _place_cold_items(
        self, user: int, scores: np.ndarray, popularity: np.ndarray
    ) -> np.ndarray:
        cold = np.array(sorted(self.cold_items_), dtype=int)
        if self.item_topics is not None and not self.is_cold_user(user):
            content = self._pad(self._content.score(user))
            # Put cold items on the blended scale via their content
            # affinity, min-max normalised like every other blend.
            scores[cold] = _minmax(content)[cold]
        else:
            # Smoothed prior: a neutral, non-zero placement so a new
            # item can be discovered instead of buried at zero.
            prior = float(np.median(_minmax(popularity))) if len(popularity) else 0.0
            scores[cold] = prior
        return scores

    def recommend_for_new_user(
        self, seed_ratings: dict[int, float], n: int = 10
    ) -> list[int]:
        """First personalised list for a user known only by seed ratings.

        With no usable profile (empty or flat seeds) this is exactly
        the popularity list; otherwise content affinity from the seed
        profile is blended 50/50 with popularity - a brand-new profile
        is a hint, not yet evidence.
        """
        popularity = self._pad(self._popularity.score(0))
        if self.item_topics is None:
            top = np.argsort(-popularity)[:n]
            return [int(i) for i in top]
        profile = profile_from_seed_ratings(seed_ratings, self.item_topics)
        if not np.any(profile):
            top = np.argsort(-popularity)[:n]
            return [int(i) for i in top]
        content = self.item_topics @ profile
        blended = blend_scores(self._pad(content), popularity, weight=0.5)
        seen = set(seed_ratings)
        if seen:
            blended[list(seen)] = -np.inf
        top = np.argpartition(-blended, kth=min(n, self.n_items - 1))[:n]
        return [int(i) for i in top[np.argsort(-blended[top])]]
