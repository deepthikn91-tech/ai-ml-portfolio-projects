"""
monitoring.py -- Rolling performance and drift monitoring for the stream.

A deployed model is not done at deployment: input distributions shift
(data drift) and accuracy decays. This module keeps a rolling window over
the consumed stream and computes two lightweight checks that mirror what
production monitoring tools (Evidently, Arize, WhyLabs) do:

  * Prediction drift -- Population Stability Index (PSI) between the
    reference score distribution (captured at training time) and the
    current window's score distribution. PSI < 0.1 = stable,
    0.1-0.25 = moderate shift, > 0.25 = significant drift.
  * Performance tracking -- rolling positive-prediction rate and, when
    delayed labels arrive with the events, rolling accuracy.

Used by consumer_inference.py; also importable/testable standalone.
"""

from collections import deque

import numpy as np

PSI_BINS = np.linspace(0.0, 1.0, 11)  # 10 equal-width score buckets


def population_stability_index(reference: np.ndarray, current: np.ndarray) -> float:
    """PSI between two score samples, with Laplace smoothing for empty bins."""
    ref_counts, _ = np.histogram(reference, bins=PSI_BINS)
    cur_counts, _ = np.histogram(current, bins=PSI_BINS)
    ref_pct = (ref_counts + 1) / (ref_counts.sum() + len(ref_counts))
    cur_pct = (cur_counts + 1) / (cur_counts.sum() + len(cur_counts))
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


class StreamMonitor:
    """Rolling-window monitor updated once per scored event."""

    def __init__(self, reference_positive_rate: float = 0.05,
                 window_size: int = 200, seed: int = 7):
        self.window_size = window_size
        self.scores = deque(maxlen=window_size)
        self.predictions = deque(maxlen=window_size)
        self.labels = deque(maxlen=window_size)
        # Reference score distribution: synthetic stand-in for the score
        # histogram captured on validation data at training time.
        rng = np.random.default_rng(seed)
        self.reference_scores = rng.beta(2, 20, size=1000)  # mostly low scores

    def update(self, score: float, prediction: int, label=None) -> None:
        self.scores.append(score)
        self.predictions.append(prediction)
        if label is not None:
            self.labels.append(label)

    def drift_psi(self) -> float:
        """PSI of the current window vs the reference distribution."""
        if len(self.scores) < 20:  # not enough data for a stable estimate
            return 0.0
        return population_stability_index(
            self.reference_scores, np.array(self.scores))

    def drift_status(self) -> str:
        psi = self.drift_psi()
        if psi < 0.1:
            return "stable"
        if psi < 0.25:
            return "moderate shift"
        return "SIGNIFICANT DRIFT"

    def rolling_accuracy(self):
        """Accuracy over the labelled part of the window (None if no labels)."""
        if not self.labels:
            return None
        preds = list(self.predictions)[-len(self.labels):]
        return float(np.mean([p == y for p, y in zip(preds, self.labels)]))

    def summary(self) -> dict:
        return {
            "events_in_window": len(self.scores),
            "positive_prediction_rate": (
                round(float(np.mean(self.predictions)), 4)
                if self.predictions else None),
            "drift_psi": round(self.drift_psi(), 4),
            "drift_status": self.drift_status(),
            "rolling_accuracy": (
                round(self.rolling_accuracy(), 4)
                if self.rolling_accuracy() is not None else None),
        }
