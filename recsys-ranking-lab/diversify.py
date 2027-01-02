"""MMR diversification re-ranking (Day 19).

Days 17-18 built and tuned a blended ranker, and both days ended
with the same shape of result: precision at or just below
popularity, and coverage only modestly above popularity's 0.1000
for the blends that contain it. A ranker can be accurate in the
Precision@K sense and still serve a list of near-duplicates -
ten items that are all the same kind of thing - because nothing
in a relevance score penalises redundancy *inside* the list.
That is the gap Day 19 addresses, with the standard tool for it:
**Maximal Marginal Relevance** (MMR, Carbonell & Goldstein,
1998).

Method, in full:

* a base ranker (here the Day 17 blended ranker, or any model
  behind the shared interface) scores every item for a user;
  those scores are min-max normalised per user to [0, 1] with
  Day 17's :func:`ranking.normalize_scores`, so ``lambda_`` means
  the same thing regardless of the base model's score scale,
* the candidate pool is the base ranker's top ``candidate_pool``
  unseen items (default 50 for a list of 10). The pool must be
  larger than the list: re-ranking only the top-n can permute
  the same set, which changes order-sensitive metrics but can
  never change Precision@K, coverage, or the set's diversity -
  a pool is what gives diversification something to trade with,
* items are then selected greedily, one at a time. Each step
  picks the remaining candidate maximising

      lambda_ * relevance - (1 - lambda_) * max_similarity_to_selected

  where similarity is cosine similarity between item topic
  vectors (the generator's item topics; in a real catalog these
  would be metadata/tag embeddings). The first pick has no
  selected set to be similar to, so it is simply the most
  relevant candidate. Ties break deterministically: higher MMR
  score, then higher relevance, then the lower item id,
* ``lambda_ = 1`` is pure relevance and reproduces the base
  ranker's ordering exactly (a control the tests pin);
  ``lambda_ = 0`` is pure diversity - it ignores relevance after
  the first pick - and is included as a diagnostic extreme, not
  a setting anyone should ship.

Diversity is measured, not asserted: :func:`intra_list_diversity`
reports the mean pairwise ``1 - cosine_similarity`` over a
recommended list, so a compare script can put Precision@K and
diversity on the same table and show the trade, whatever it
turns out to be on this generator. One expectation is stated in
advance: Day 4 showed topic affinity is a weak relevance signal
here, so topic diversity may or may not correspond to anything
users would value - Day 19 measures the precision cost of buying
it, it does not claim the diversity is intrinsically good.

Run ``python compare_mmr.py`` for the lambda sweep on the
default dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from models import BaseRecommender
from ranking import normalize_scores

DEFAULT_LAMBDA = 0.5
DEFAULT_CANDIDATE_POOL = 50


def validate_lambda(lambda_: float) -> float:
    """Validate an MMR trade-off weight and return it as a float.

    ``lambda_`` must lie in [0, 1]: outside that range the MMR
    objective stops being a trade-off (a negative weight would
    *reward* redundancy, a weight above 1 would penalise
    relevance itself), and failing here is clearer than a
    silently strange list downstream.
    """
    value = float(lambda_)
    if not np.isfinite(value):
        raise ValueError(f"lambda_ must be finite, got {lambda_}")
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"lambda_ must be in [0, 1], got {value}")
    return value


def topic_similarity(item_topics: np.ndarray) -> np.ndarray:
    """Cosine similarity between item topic vectors.

    Rows of ``item_topics`` are L2-normalised before the product,
    so items whose topic mixes have different scales still
    compare by direction. A zero-vector item (no topic mass) gets
    similarity 0 to everything, including itself: it is neither
    similar nor dissimilar, it is unknown - and treating it as
    maximally diverse would let unknown items win a diversity
    objective by default. The diagonal is set to 1 for a
    non-degenerate item (an item is identical to itself), which
    is what :func:`intra_list_diversity` expects of a similarity
    matrix; the MMR selection below never compares an item to
    itself because selected items leave the candidate set.
    """
    topics = np.asarray(item_topics, dtype=np.float64)
    if topics.ndim != 2:
        raise ValueError("item_topics must be a 2-D (n_items, n_topics) array")
    if not np.isfinite(topics).all():
        raise ValueError("item_topics must contain only finite values")
    norms = np.linalg.norm(topics, axis=1, keepdims=True)
    unit = np.divide(topics, norms, out=np.zeros_like(topics), where=norms > 0)
    sim = unit @ unit.T
    sim = np.clip(sim, -1.0, 1.0)
    has_direction = (norms.ravel() > 0)
    np.fill_diagonal(sim, np.where(has_direction, 1.0, 0.0))
    return sim


def mmr_select(
    relevance: np.ndarray,
    similarity: np.ndarray,
    n: int,
    lambda_: float = DEFAULT_LAMBDA,
) -> list[int]:
    """Greedily select up to ``n`` items by the MMR objective.

    ``relevance`` is one user's score vector (higher is better;
    ``-inf`` marks items that must not be selected, e.g. seen
    items the caller has masked). ``similarity`` is the square
    item-item matrix from :func:`topic_similarity`. The greedy
    loop is exact, not approximate: at this project's scale
    (pools of tens of items) re-scoring every remaining candidate
    at every step is cheap, and an exact loop keeps the
    tie-breaking - and therefore the output - fully
    deterministic.
    """
    lam = validate_lambda(lambda_)
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    rel = np.asarray(relevance, dtype=np.float64)
    if rel.ndim != 1:
        raise ValueError("relevance must be a 1-D score vector")
    sim = np.asarray(similarity, dtype=np.float64)
    if sim.shape != (len(rel), len(rel)):
        raise ValueError(
            f"similarity must be square with one row per item, "
            f"got shape {sim.shape} for {len(rel)} items"
        )
    candidates = [int(i) for i in np.flatnonzero(np.isfinite(rel))]
    selected: list[int] = []
    while candidates and len(selected) < n:
        best_item = -1
        best_key: tuple[float, float, int] | None = None
        for item in candidates:
            if selected:
                redundancy = float(max(sim[item, s] for s in selected))
            else:
                redundancy = 0.0
            mmr = lam * float(rel[item]) - (1.0 - lam) * redundancy
            key = (mmr, float(rel[item]), -item)
            if best_key is None or key > best_key:
                best_key = key
                best_item = item
        selected.append(best_item)
        candidates.remove(best_item)
    return selected


def intra_list_diversity(items: list[int], similarity: np.ndarray) -> float:
    """Mean pairwise ``1 - similarity`` over a recommended list.

    A list of zero or one item has no pairs, so its diversity is
    defined as 0.0 rather than left undefined - callers averaging
    over users get a number for every user, and a one-item list
    genuinely demonstrates no diversity. Identical-topic items
    contribute 0 to the mean; orthogonal items contribute 1.
    """
    if len(items) < 2:
        return 0.0
    sim = np.asarray(similarity, dtype=np.float64)
    total = 0.0
    pairs = 0
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            total += 1.0 - float(sim[items[i], items[j]])
            pairs += 1
    return total / pairs if pairs else 0.0


class MMRReranker(BaseRecommender):
    """A base ranker re-ranked for diversity by MMR (Day 19).

    ``base`` is any fitted-interface recommender; this wrapper
    fits it on the same train frame, takes its top
    ``candidate_pool`` unseen items per user, and greedily
    re-selects the final list by the MMR objective over item
    topic similarity. ``score`` returns the base model's scores
    unchanged - MMR is a list-construction rule, not a score, and
    pretending otherwise would let score-based callers consume a
    number that was never a per-item quantity - so only
    ``recommend`` is overridden. With ``lambda_ = 1`` the
    override reproduces the base model's ``recommend`` exactly,
    provided ``candidate_pool`` is at least the list size.
    """

    def __init__(
        self,
        base: BaseRecommender,
        item_topics: np.ndarray,
        lambda_: float = DEFAULT_LAMBDA,
        candidate_pool: int = DEFAULT_CANDIDATE_POOL,
    ) -> None:
        """Validate and store the base model, topics and settings."""
        if candidate_pool < 1:
            raise ValueError(f"candidate_pool must be >= 1, got {candidate_pool}")
        self.base = base
        self.item_topics = np.asarray(item_topics, dtype=np.float64)
        if self.item_topics.ndim != 2:
            raise ValueError("item_topics must be a 2-D (n_items, n_topics) array")
        if not np.isfinite(self.item_topics).all():
            raise ValueError("item_topics must contain only finite values")
        self.lambda_ = validate_lambda(lambda_)
        self.candidate_pool = int(candidate_pool)
        self.similarity_ = topic_similarity(self.item_topics)

    def fit(self, train: pd.DataFrame) -> "MMRReranker":
        """Fit the base model and align the catalog width with it."""
        super().fit(train)
        self.base.fit(train)
        self.n_items = max(
            self.n_items,
            int(getattr(self.base, "n_items", self.n_items)),
            int(self.item_topics.shape[0]),
        )
        return self

    def score(self, user: int) -> np.ndarray:
        """Return the base model's scores, padded to catalog width."""
        scores = np.asarray(self.base.score(user), dtype=np.float64)
        if len(scores) >= self.n_items:
            return scores[: self.n_items]
        return np.pad(scores, (0, self.n_items - len(scores)))

    def recommend(self, user: int, n: int = 10) -> list[int]:
        """MMR-select ``n`` items from the base model's candidate pool."""
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        relevance = normalize_scores(self.score(user))
        seen = self.seen_.get(user, set())
        if seen:
            relevance[list(seen)] = -np.inf
        pool_size = max(self.candidate_pool, n)
        finite = np.flatnonzero(np.isfinite(relevance))
        if len(finite) == 0:
            return []
        order = finite[np.argsort(-relevance[finite], kind="stable")]
        pool = [int(i) for i in order[:pool_size]]
        pool_relevance = np.full(self.n_items, -np.inf)
        pool_relevance[pool] = relevance[pool]
        return mmr_select(pool_relevance, self.similarity_, n, lambda_=self.lambda_)


def evaluate_diversity(
    model: BaseRecommender,
    test: pd.DataFrame,
    similarity: np.ndarray,
    k: int = 10,
) -> dict:
    """Mean intra-list diversity of a fitted model's lists on ``test``.

    Diversity is averaged per user over the users the test frame
    actually contains (the same users the ranking harness scores),
    so a diversity number and a Precision@K number from the same
    run describe the same lists for the same people.
    """
    users = sorted(int(u) for u in test["user"].unique())
    if not users:
        return {"ild@k": 0.0, "n_users": 0}
    values = [
        intra_list_diversity(model.recommend(user, n=k), similarity)
        for user in users
    ]
    return {"ild@k": float(np.mean(values)), "n_users": len(users)}
