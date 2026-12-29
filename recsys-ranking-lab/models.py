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
models here, not another model). Week 2 adds collaborative filtering:
user-based kNN (Day 8) and item-based kNN with top-k similarity
sparsification (Day 9), plus Pearson and adjusted-cosine similarity
variants for the item model (Day 10). Week 3 adds matrix
factorization: truncated SVD over the user-mean-centred matrix
(Day 15).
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


class UserKNNRecommender(BaseRecommender):
    """Personalized model (Day 8): user-based kNN collaborative filtering.

    Week 1's finding was that topic features cannot beat popularity on
    this generator, and the oracle probe showed the missing signal is
    not in the topics. This model reads the signal Week 1 could not:
    the interaction patterns themselves. Two users who rated the same
    items similarly in the past are likely to agree on unseen items.

    Method, in full:

    * centre each user's ratings on that user's own mean, so a
      generous rater and a harsh rater are comparable and an item a
      user rated below their mean counts as negative evidence,
    * compute cosine similarity between users on the centred matrix
      (missing entries are 0 after centring, i.e. neutral),
    * keep only the ``n_neighbors`` most similar users per user
      (self-similarity is excluded; negative similarities are dropped
      because an anti-correlated neighbour is not evidence for a
      positive prediction under this scoring rule),
    * predict a score as the user's own mean plus the
      similarity-weighted average of neighbours' centred ratings,
      normalised by the sum of absolute similarities.

    A user with no positive-similarity neighbours (unseen, or a
    profile orthogonal to everyone else) falls back to the
    Bayesian-smoothed popularity ordering, the same honest fallback
    the content-based model uses. Neighbourhood size is a constructor
    argument so Day 11 can sweep it without editing the model.

    Day 13 adds ``shrinkage``: a similarity computed from very few
    co-rated items is mostly noise (two users who both rated one
    blockbuster 5 stars are not thereby twins), so each similarity
    is multiplied by ``n_co / (n_co + shrinkage)``, where ``n_co``
    is the pair's co-rating count. ``shrinkage=0`` (the default)
    reproduces the Day 8 model exactly; larger values trust only
    similarities backed by many shared ratings.
    """

    def __init__(self, n_neighbors: int = 20, shrinkage: float = 0.0) -> None:
        """Validate and store the neighbourhood size and shrinkage."""
        if n_neighbors < 1:
            raise ValueError(f"n_neighbors must be >= 1, got {n_neighbors}")
        if shrinkage < 0:
            raise ValueError(f"shrinkage must be >= 0, got {shrinkage}")
        self.n_neighbors = int(n_neighbors)
        self.shrinkage = float(shrinkage)

    def fit(self, train: pd.DataFrame) -> "UserKNNRecommender":
        """Compute user means, cosine similarities and top neighbours."""
        super().fit(train)
        counts = (self.matrix_ > 0).sum(axis=1)
        sums = self.matrix_.sum(axis=1)
        self.user_means_ = np.divide(
            sums, counts, out=np.full(self.n_users, 3.0), where=counts > 0
        )
        centred = np.where(
            self.matrix_ > 0, self.matrix_ - self.user_means_[:, None], 0.0
        )
        self.centred_ = centred
        norms = np.linalg.norm(centred, axis=1)
        denom = np.outer(norms, norms)
        sim = np.divide(
            centred @ centred.T, denom, out=np.zeros_like(denom), where=denom > 0
        )
        np.fill_diagonal(sim, 0.0)
        observed = (self.matrix_ > 0).astype(np.float64)
        self.co_ratings_ = observed @ observed.T
        if self.shrinkage > 0:
            sim = sim * self.co_ratings_ / (self.co_ratings_ + self.shrinkage)
        sim = np.clip(sim, 0.0, None)
        np.fill_diagonal(sim, 0.0)
        self.similarity_ = sim
        k = min(self.n_neighbors, max(self.n_users - 1, 0))
        neighbours = np.zeros((self.n_users, k), dtype=int)
        weights = np.zeros((self.n_users, k), dtype=np.float64)
        if k:
            # Selection copy with the diagonal at -1, so a user can
            # never be their own neighbour even when every true
            # similarity is 0 and ties would otherwise include self.
            select = sim.copy()
            np.fill_diagonal(select, -1.0)
            part = np.argpartition(-select, kth=k - 1, axis=1)[:, :k]
            part_weights = np.take_along_axis(sim, part, axis=1)
            order = np.argsort(-part_weights, axis=1)
            neighbours = np.take_along_axis(part, order, axis=1)
            weights = np.take_along_axis(part_weights, order, axis=1)
        self.neighbours_ = neighbours
        self.neighbour_weights_ = weights
        # Popularity fallback for neighbour-less users.
        item_counts = (self.matrix_ > 0).sum(axis=0)
        item_means = np.divide(
            self.matrix_.sum(axis=0),
            item_counts,
            out=np.zeros(self.n_items),
            where=item_counts > 0,
        )
        smoothed = (item_means * item_counts + 3.0 * 5.0) / (item_counts + 5.0)
        self.popularity_ = smoothed * np.log1p(item_counts)
        return self

    def score(self, user: int) -> np.ndarray:
        """Similarity-weighted centred neighbour ratings plus user mean."""
        if not (0 <= user < self.n_users):
            return self.popularity_.copy()
        idx = self.neighbours_[user]
        w = self.neighbour_weights_[user]
        if w.size == 0 or float(w.sum()) <= 0.0:
            return self.popularity_.copy()
        weighted = w @ self.centred_[idx]
        denom = float(np.abs(w).sum())
        return self.user_means_[user] + weighted / denom


class ItemKNNRecommender(BaseRecommender):
    """Personalized model (Day 9): item-based kNN collaborative filtering.

    Day 8's user-based kNN asks "which users are like this user?";
    this model asks the transposed question: "which items are like
    the items this user already liked?" Item-item similarities are
    usually more stable than user-user similarities (an item's
    audience changes more slowly than a user's taste in a growing
    catalog), and they can be precomputed once and reused for every
    user - the classic item-based CF argument (Sarwar et al., 2001).

    Method, in full:

    * compute item-item similarity between items over their rating
      vectors (columns of the user-item matrix; missing entries are
      0). The ``similarity`` constructor argument selects the form
      (Day 10 compares all three on the same split):

      - ``"cosine"`` (Day 9 default): plain cosine over the raw
        rating vectors. Ratings here are all positive, so every
        similarity lands in [0, 1] - and, as Day 9 measured, the
        scores collapse toward each user's mean.
      - ``"pearson"``: cosine over item-mean-centred vectors (each
        item's ratings centred on that item's own mean over its
        raters). This is the vectorised form of Pearson correlation
        between items: the numerator matches the pairwise form, but
        the norms run over all users rather than co-raters only.
        Similarities are signed, in [-1, 1].
      - ``"adjusted_cosine"``: cosine over user-mean-centred
        vectors (each rating centred on the rating *user's* mean,
        Sarwar et al.'s adjusted cosine). This removes each user's
        personal rating scale before items are compared, which is
        the centring user-kNN already benefits from on its axis.
        Also signed, in [-1, 1], with the same vectorised-norm
        simplification as Pearson.

      Signed similarities are kept, not clipped: a strongly negative
      similarity is real evidence (users who loved an item's
      neighbours tended to rate *this* item below their own mean),
      and the scoring rule below uses it as such. Sparsification
      therefore ranks neighbours by absolute similarity.
    * sparsify: keep only the ``n_neighbors`` strongest similarities
      per item (by absolute value for the signed variants) and zero
      the rest (self-similarity excluded). The dense similarity
      matrix is ``n_items`` squared; top-k sparsification is what
      makes item-kNN cheap to store and score in a real catalog, and
      it also drops the long tail of near-zero similarities that are
      mostly co-rating noise. The sparsified matrix is row-wise, so
      it need not stay symmetric: item A can keep B in its top-k
      while B drops A,
    * predict a user's score for an item as the similarity-weighted
      average of that user's own ratings for the item's kept
      neighbours, normalised by the sum of absolute weights over
      the neighbours the user actually rated.

    An item none of whose kept neighbours the user rated gets that
    user's own mean rating (a neutral score, not a guess); an
    unseen user, who rated nothing, falls back to the
    Bayesian-smoothed popularity ordering, the same honest fallback
    the other personalized models use.
    """

    SIMILARITIES = ("cosine", "pearson", "adjusted_cosine")

    def __init__(
        self,
        n_neighbors: int = 20,
        similarity: str = "cosine",
        shrinkage: float = 0.0,
    ) -> None:
        """Validate and store neighbourhood size, similarity, shrinkage.

        ``shrinkage`` is Day 13's significance weighting, as in
        :class:`UserKNNRecommender`: each item-item similarity is
        multiplied by ``n_co / (n_co + shrinkage)`` over the pair's
        co-rating count, so similarities resting on one or two
        shared raters shrink toward 0. The default 0 reproduces
        Days 9-10 exactly.
        """
        if n_neighbors < 1:
            raise ValueError(f"n_neighbors must be >= 1, got {n_neighbors}")
        if similarity not in self.SIMILARITIES:
            raise ValueError(
                f"similarity must be one of {self.SIMILARITIES}, got {similarity!r}"
            )
        if shrinkage < 0:
            raise ValueError(f"shrinkage must be >= 0, got {shrinkage}")
        self.n_neighbors = int(n_neighbors)
        self.similarity = similarity
        self.shrinkage = float(shrinkage)

    def _similarity_matrix(self) -> np.ndarray:
        """Dense item-item similarity in the configured form, zero diagonal."""
        if self.similarity == "cosine":
            vectors = self.matrix_
        elif self.similarity == "pearson":
            counts = (self.matrix_ > 0).sum(axis=0)
            means = np.divide(
                self.matrix_.sum(axis=0),
                counts,
                out=np.zeros(self.n_items),
                where=counts > 0,
            )
            vectors = np.where(
                self.matrix_ > 0, self.matrix_ - means[None, :], 0.0
            )
        else:  # adjusted_cosine
            counts = (self.matrix_ > 0).sum(axis=1)
            means = np.divide(
                self.matrix_.sum(axis=1),
                counts,
                out=np.full(self.n_users, 3.0),
                where=counts > 0,
            )
            vectors = np.where(
                self.matrix_ > 0, self.matrix_ - means[:, None], 0.0
            )
        norms = np.linalg.norm(vectors, axis=0)
        denom = np.outer(norms, norms)
        dense = np.divide(
            vectors.T @ vectors,
            denom,
            out=np.zeros_like(denom),
            where=denom > 0,
        )
        np.fill_diagonal(dense, 0.0)
        if self.similarity == "cosine":
            dense = np.clip(dense, 0.0, None)
        if self.shrinkage > 0:
            observed = (self.matrix_ > 0).astype(np.float64)
            co_ratings = observed.T @ observed
            dense = dense * co_ratings / (co_ratings + self.shrinkage)
            np.fill_diagonal(dense, 0.0)
        return dense

    def fit(self, train: pd.DataFrame) -> "ItemKNNRecommender":
        """Compute item similarities and sparsify to top-k per item."""
        super().fit(train)
        dense = self._similarity_matrix()
        self.dense_similarity_ = dense
        k = min(self.n_neighbors, max(self.n_items - 1, 0))
        neighbours = np.zeros((self.n_items, k), dtype=int)
        weights = np.zeros((self.n_items, k), dtype=np.float64)
        sparse = np.zeros_like(dense)
        if k:
            # Selection runs on absolute similarity (signed variants
            # keep their strongest negative neighbours too), with the
            # diagonal at -1 so an item can never be its own
            # neighbour even when every true similarity is 0 and ties
            # would otherwise include self.
            select = np.abs(dense)
            np.fill_diagonal(select, -1.0)
            part = np.argpartition(-select, kth=k - 1, axis=1)[:, :k]
            part_weights = np.take_along_axis(dense, part, axis=1)
            order = np.argsort(-np.abs(part_weights), axis=1)
            neighbours = np.take_along_axis(part, order, axis=1)
            weights = np.take_along_axis(part_weights, order, axis=1)
            rows = np.arange(self.n_items)[:, None]
            sparse[rows, neighbours] = weights
        self.neighbours_ = neighbours
        self.neighbour_weights_ = weights
        self.similarity_ = sparse
        counts = (self.matrix_ > 0).sum(axis=1)
        sums = self.matrix_.sum(axis=1)
        self.user_means_ = np.divide(
            sums, counts, out=np.full(self.n_users, 3.0), where=counts > 0
        )
        # Popularity fallback for unseen users.
        item_counts = (self.matrix_ > 0).sum(axis=0)
        item_means = np.divide(
            self.matrix_.sum(axis=0),
            item_counts,
            out=np.zeros(self.n_items),
            where=item_counts > 0,
        )
        smoothed = (item_means * item_counts + 3.0 * 5.0) / (item_counts + 5.0)
        self.popularity_ = smoothed * np.log1p(item_counts)
        return self

    def score(self, user: int) -> np.ndarray:
        """Similarity-weighted average of the user's ratings per item."""
        if not (0 <= user < self.n_users):
            return self.popularity_.copy()
        ratings = self.matrix_[user]
        rated = ratings > 0
        if not rated.any():
            return self.popularity_.copy()
        numerator = self.similarity_ @ ratings
        denominator = np.abs(self.similarity_) @ rated.astype(np.float64)
        scores = np.divide(
            numerator,
            denominator,
            out=np.full(self.n_items, self.user_means_[user]),
            where=denominator > 0,
        )
        return scores


class SVDRecommender(BaseRecommender):
    """Personalized model (Day 15): truncated SVD matrix factorization.

    Week 2's neighbour models read interactions through raw agreement
    between users or items, and Day 14 pinned their ceiling: no kNN
    configuration beats popularity on Precision@10, and the closest
    row buys its precision by collapsing coverage toward popularity's
    own. This model changes the model class. Instead of averaging
    neighbours, it compresses the whole rating matrix into latent
    factors - directions of co-variation that no single user or item
    owns - and predicts from that compressed representation.

    Method, in full:

    * centre each user's ratings on that user's own mean (the same
      centring that made user-kNN work on Day 8), with missing
      entries 0 after centring, i.e. neutral,
    * compute the full singular value decomposition of the centred
      matrix with ``numpy.linalg.svd`` and keep only the top
      ``n_factors`` singular values/vectors (truncated SVD),
    * a user's score for every item is their mean plus the
      reconstruction of their centred row from those factors:
      ``U_k diag(s_k) Vt_k``. The factors are stored as
      ``user_factors_`` (``U_k diag(s_k)``) and ``item_factors_``
      (``Vt_k`` transposed), so a score is also a dot product of a
      user factor vector with an item factor vector - the form a
      production factorization model serves.

    Truncation is the regularizer here: keeping every factor would
    reproduce the centred matrix exactly, including its noise (and
    its zeros, i.e. it would predict "user mean" for every unseen
    item and rank nothing). Keeping few factors forces the model to
    explain ratings through shared structure only. How many factors
    this generator actually supports is Day 16's sweep, not a claim
    made in advance; the default (20) is a starting point in the
    middle of that sweep's range, not a tuned optimum.

    Two honest limits:

    * SVD is computed on the dense centred matrix in one shot - the
      right tool at this project's scale (300 x 200) and the clearest
      way to show the math, but not how a large catalog trains
      (stochastic gradient descent on observed entries only, e.g.
      classic matrix factorization, scales because it never builds
      the dense matrix or imputes zeros for missing entries). The
      zero-imputation is a real modelling choice, documented here:
      an unrated item counts as "rated at this user's mean", which
      biases factors toward the observed pattern's complement less
      than raw-value imputation would, but it is still imputation.
    * an unseen user has no factor vector; ``score`` falls back to
      the Bayesian-smoothed popularity ordering, the same honest
      fallback the other personalized models use.
    """

    def __init__(self, n_factors: int = 20) -> None:
        """Validate and store the number of latent factors to keep."""
        if n_factors < 1:
            raise ValueError(f"n_factors must be >= 1, got {n_factors}")
        self.n_factors = int(n_factors)

    def fit(self, train: pd.DataFrame) -> "SVDRecommender":
        """Centre by user mean and compute the truncated SVD."""
        super().fit(train)
        counts = (self.matrix_ > 0).sum(axis=1)
        sums = self.matrix_.sum(axis=1)
        self.user_means_ = np.divide(
            sums, counts, out=np.full(self.n_users, 3.0), where=counts > 0
        )
        centred = np.where(
            self.matrix_ > 0, self.matrix_ - self.user_means_[:, None], 0.0
        )
        self.centred_ = centred
        u, s, vt = np.linalg.svd(centred, full_matrices=False)
        k = min(self.n_factors, s.size)
        self.n_factors_effective_ = int(k)
        self.singular_values_ = s[:k].copy()
        self.user_factors_ = u[:, :k] * s[:k][None, :]
        self.item_factors_ = vt[:k].T.copy()
        self.reconstructed_ = self.user_factors_ @ self.item_factors_.T
        # Popularity fallback for unseen users.
        item_counts = (self.matrix_ > 0).sum(axis=0)
        item_means = np.divide(
            self.matrix_.sum(axis=0),
            item_counts,
            out=np.zeros(self.n_items),
            where=item_counts > 0,
        )
        smoothed = (item_means * item_counts + 3.0 * 5.0) / (item_counts + 5.0)
        self.popularity_ = smoothed * np.log1p(item_counts)
        return self

    def score(self, user: int) -> np.ndarray:
        """User mean plus the truncated reconstruction of their row."""
        if not (0 <= user < self.n_users):
            return self.popularity_.copy()
        return self.user_means_[user] + self.reconstructed_[user]

    def explained_variance_ratio(self) -> float:
        """Share of centred-matrix energy kept by the truncation.

        Computed from the singular values as ``sum(s_k**2) /
        sum(s_all**2)`` over the factors this fit kept, relative to
        the full decomposition recomputed from the stored centred
        matrix - a scale-free summary of how much structure the
        chosen factor count retains, used by Day 16's sweep.
        """
        if not hasattr(self, "centred_"):
            raise ValueError("model is not fitted yet")
        full = np.linalg.svd(self.centred_, compute_uv=False)
        total = float(np.sum(full ** 2))
        if total <= 0.0:
            return 0.0
        return float(np.sum(self.singular_values_ ** 2) / total)
