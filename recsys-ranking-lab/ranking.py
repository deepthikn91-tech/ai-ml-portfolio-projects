"""Score blending: a linear learning-to-rank stage (Day 17).

Weeks 1-2 and the first half of Week 3 each produced a model that
loses to popularity on Precision@10 on its own - but they lose in
different ways, with very different coverage (popularity 0.1000,
user-kNN 0.5050 at its best shrinkage, item-kNN adjusted 0.7200,
SVD at 1 factor tying popularity exactly). A production recommender
rarely ships one model's raw scores; it blends several models'
scores into one ranking, which is the two-stage design this
project's README has promised since Day 1 (candidate generation,
then ranking). Day 17 builds that stage in its simplest honest
form: a **linear blend**.

Method, in full:

* every component model is fitted on the same train frame,
* for a user, each component's score vector is min-max normalised
  to [0, 1] *per user* before blending. This step is not cosmetic:
  the components' scores live on incomparable scales (popularity
  is a smoothed log-count around 10-20, kNN scores are ratings on
  1-5, SVD scores are user means plus a reconstruction, content
  scores are topic dot products under 1), so a raw weighted sum
  would be decided by whichever model happens to use the largest
  numbers, not by the weights. Min-max per user puts every model
  on the same [0, 1] footing for that user; a constant score
  vector normalises to zeros (it carries no ordering for that
  user, so it should contribute none),
* the blended score is the weighted sum of the normalised
  vectors, with weights normalised to sum to 1. Weights must be
  non-negative: a negative weight would mean "rank what this
  model likes *last*", which is a different (and here unwanted)
  claim than a small positive weight.

What Day 17 deliberately does **not** do is tune the weights.
The comparison script (``compare_blending.py``) evaluates a small
set of fixed, pre-stated presets - equal weights, popularity-heavy,
personalized-only - chosen from the design above, not searched.
Searching weights on the test split would fit the evaluation
itself; Day 18 tunes weights properly, on a validation split
carved from train, and only then measures the tuned blend on the
test split this module's presets are reported on.

One structural honesty note the presets make visible: Day 16
showed the 1-factor SVD *is* essentially popularity (item factor
0 correlates 0.8698 with item counts, its top-10 is popularity's
top-10). Any blend that includes both therefore weights the
popularity signal twice, however the weight vector is written -
``compare_blending.py`` states its component set openly so that
double-counting is a documented property, not a hidden one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from models import BaseRecommender


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    """Min-max normalise one user's score vector to [0, 1].

    A constant vector (a model with no ordering opinion for this
    user) normalises to all zeros, so it contributes nothing to a
    blend rather than a flat offset that would still be harmless
    for ranking but misleading to read. Non-finite entries are
    treated as the minimum, matching how the cold-start module
    handles them: an unscored item should not win a blend by
    carrying ``inf``.
    """
    out = np.asarray(scores, dtype=np.float64).copy()
    finite = np.isfinite(out)
    if not finite.any():
        return np.zeros_like(out)
    lo = float(out[finite].min())
    hi = float(out[finite].max())
    if hi <= lo:
        return np.zeros_like(out)
    result = np.zeros_like(out)
    result[finite] = (out[finite] - lo) / (hi - lo)
    return result


def validate_weights(
    weights: dict[str, float], model_names: list[str] | tuple[str, ...]
) -> dict[str, float]:
    """Validate blend weights and return them normalised to sum 1.

    Every key must name a component model, every weight must be
    finite and non-negative, and at least one weight must be
    positive - an all-zero blend ranks nothing, and failing here
    is clearer than a silently arbitrary ordering downstream.
    Models missing from ``weights`` get weight 0 (they are fitted
    but do not contribute), which lets a preset switch a component
    off without rebuilding the component set.
    """
    names = list(model_names)
    if not names:
        raise ValueError("a blend needs at least one component model")
    unknown = sorted(set(weights) - set(names))
    if unknown:
        raise ValueError(f"weights name unknown models: {unknown}")
    cleaned: dict[str, float] = {}
    for name in names:
        value = float(weights.get(name, 0.0))
        if not np.isfinite(value):
            raise ValueError(f"weight for {name!r} must be finite, got {value}")
        if value < 0.0:
            raise ValueError(f"weight for {name!r} must be >= 0, got {value}")
        cleaned[name] = value
    total = sum(cleaned.values())
    if total <= 0.0:
        raise ValueError("at least one blend weight must be positive")
    return {name: value / total for name, value in cleaned.items()}


class BlendedRecommender(BaseRecommender):
    """Linear blend of several fitted recommenders (Day 17).

    ``models`` maps a short name to any ``BaseRecommender``; all
    components are fitted on the same train frame this blend is
    fitted on. ``weights`` maps the same names to non-negative
    weights (see :func:`validate_weights`); omitting it blends
    every component equally, the neutral starting point Day 18's
    tuning will move away from on a validation split.

    The blend inherits ``recommend`` from the base class, so seen
    items are excluded exactly as for every other model, and a
    user no component knows falls back through each component's
    own fallback (in practice the popularity ordering, since every
    component here falls back to it) - the blend invents no
    fallback of its own.
    """

    def __init__(
        self,
        models: dict[str, BaseRecommender],
        weights: dict[str, float] | None = None,
    ) -> None:
        """Validate and store the component models and weights."""
        if not models:
            raise ValueError("a blend needs at least one component model")
        self.models = dict(models)
        raw = (
            {name: 1.0 for name in self.models}
            if weights is None
            else dict(weights)
        )
        self.weights_ = validate_weights(raw, list(self.models))

    def fit(self, train: pd.DataFrame) -> "BlendedRecommender":
        """Fit every component on ``train`` and align catalog widths."""
        super().fit(train)
        for model in self.models.values():
            model.fit(train)
        self.n_items = max(
            [self.n_items]
            + [int(getattr(m, "n_items", self.n_items)) for m in self.models.values()]
        )
        return self

    def _pad(self, scores: np.ndarray) -> np.ndarray:
        """Pad or truncate a component's scores to the blend's width."""
        out = np.asarray(scores, dtype=np.float64)
        if len(out) >= self.n_items:
            return out[: self.n_items]
        return np.pad(out, (0, self.n_items - len(out)))

    def score(self, user: int) -> np.ndarray:
        """Weighted sum of the components' per-user normalised scores."""
        blended = np.zeros(self.n_items, dtype=np.float64)
        for name, model in self.models.items():
            weight = self.weights_[name]
            if weight == 0.0:
                continue
            blended += weight * normalize_scores(self._pad(model.score(user)))
        return blended
