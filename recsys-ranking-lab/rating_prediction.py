"""Rating prediction - RMSE/MAE alongside ranking output (Day 12).

Every table so far in this project is a ranking table: Precision@K
asks whether held-out items land in a top-K list, and it does not
care whether a model thinks an item deserves 5 stars or 3.1. Day 12
adds the complementary question - when a model does put a number on
a (user, item) pair, how close is that number to the rating the user
actually gave? - measured the standard way:

* ``rmse`` - root mean squared error; penalises large misses more
  than small ones, so it exposes occasional confident blunders,
* ``mae`` - mean absolute error; the typical miss in rating units,
* ``bias`` - mean signed error (prediction minus actual); near zero
  can still hide large cancelling errors, which is why it is
  reported next to RMSE/MAE and never instead of them.

Predictors share one small interface - ``fit(train)`` and
``predict(user, item)`` returning a rating on the 1-5 scale:

* the mean baselines (:class:`GlobalMeanPredictor`,
  :class:`UserMeanPredictor`, :class:`ItemMeanPredictor`) - the
  rating-prediction floors, exactly analogous to Day 3's ranking
  baselines: a personalized predictor that cannot beat the global
  mean has learned nothing about ratings,
* :class:`BiasPredictor` - global mean plus a per-user bias and a
  per-item bias (each the mean residual on train, computed user
  first, then item on what is left). This is the classic
  "baseline predictor" of the Netflix Prize literature: most of
  rating prediction is knowing who rates generously and which
  items rate highly, before any taste modelling at all,
* :class:`ScoreModelPredictor` - an adapter over the ranking models
  whose ``score`` output is already on the rating scale:
  user-kNN (a user mean plus a similarity-weighted centred average)
  and item-kNN (a similarity-weighted average of the user's own
  ratings). Predictions are clipped to [1, 5], the scale the
  generator emits.

Two ranking models are deliberately NOT adapted, and the reason is
the point of the day: popularity's score is a smoothed mean times
``log1p(count)`` and the content model's score is a topic dot
product - neither number claims to be a rating, so an RMSE computed
from them would measure a unit mismatch, not accuracy. Rating
prediction only makes sense for models that predict ratings; the
combined table therefore shows ranking metrics for every model and
RMSE/MAE only where the number is honestly a rating.

Run ``python rating_prediction.py`` for the combined table on the
default dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from compare_baselines import evaluate_model
from config import build_dataset, parse_args
from models import ItemKNNRecommender, PopularityRecommender, UserKNNRecommender

RATING_MIN = 1.0
RATING_MAX = 5.0


def rmse(errors: np.ndarray) -> float:
    """Root mean squared error of a signed-error array."""
    values = np.asarray(errors, dtype=np.float64)
    if values.size == 0:
        raise ValueError("rmse needs at least one error")
    return float(np.sqrt(np.mean(values**2)))


def mae(errors: np.ndarray) -> float:
    """Mean absolute error of a signed-error array."""
    values = np.asarray(errors, dtype=np.float64)
    if values.size == 0:
        raise ValueError("mae needs at least one error")
    return float(np.mean(np.abs(values)))


def clip_rating(value: float) -> float:
    """Clip a raw prediction onto the generator's 1-5 rating scale."""
    return float(min(RATING_MAX, max(RATING_MIN, float(value))))


class GlobalMeanPredictor:
    """Floor predictor: every (user, item) gets the train global mean."""

    def fit(self, train: pd.DataFrame) -> "GlobalMeanPredictor":
        """Store the mean of every rating in ``train``."""
        if len(train) == 0:
            raise ValueError("cannot fit a predictor on an empty train frame")
        self.global_mean_ = float(train["rating"].mean())
        return self

    def predict(self, user: int, item: int) -> float:
        """Return the global mean, whoever and whatever is asked."""
        return self.global_mean_


class UserMeanPredictor:
    """Predictor: each user gets their own train mean rating.

    Unseen users fall back to the global mean - there is no per-user
    number to invent for someone with no history.
    """

    def fit(self, train: pd.DataFrame) -> "UserMeanPredictor":
        """Store per-user mean ratings and the global-mean fallback."""
        if len(train) == 0:
            raise ValueError("cannot fit a predictor on an empty train frame")
        self.global_mean_ = float(train["rating"].mean())
        self.user_means_ = train.groupby("user")["rating"].mean().to_dict()
        return self

    def predict(self, user: int, item: int) -> float:
        """Return ``user``'s train mean, or the global mean if unseen."""
        return float(self.user_means_.get(int(user), self.global_mean_))


class ItemMeanPredictor:
    """Predictor: each item gets its own train mean rating.

    Unseen items fall back to the global mean, for the same reason
    unseen users do in :class:`UserMeanPredictor`.
    """

    def fit(self, train: pd.DataFrame) -> "ItemMeanPredictor":
        """Store per-item mean ratings and the global-mean fallback."""
        if len(train) == 0:
            raise ValueError("cannot fit a predictor on an empty train frame")
        self.global_mean_ = float(train["rating"].mean())
        self.item_means_ = train.groupby("item")["rating"].mean().to_dict()
        return self

    def predict(self, user: int, item: int) -> float:
        """Return ``item``'s train mean, or the global mean if unseen."""
        return float(self.item_means_.get(int(item), self.global_mean_))


class BiasPredictor:
    """Predictor: global mean + user bias + item bias.

    A user's bias is their mean residual from the global mean on
    train (do they rate generously or harshly?); an item's bias is
    its mean residual *after* the user biases are removed (is the
    item rated highly even accounting for who rated it?). Users and
    items absent from train contribute a bias of 0, so an entirely
    unseen pair gets exactly the global mean. Predictions are
    clipped to [1, 5].
    """

    def fit(self, train: pd.DataFrame) -> "BiasPredictor":
        """Compute the global mean, then user biases, then item biases."""
        if len(train) == 0:
            raise ValueError("cannot fit a predictor on an empty train frame")
        self.global_mean_ = float(train["rating"].mean())
        frame = train.assign(residual=train["rating"] - self.global_mean_)
        self.user_bias_ = frame.groupby("user")["residual"].mean().to_dict()
        frame = frame.assign(
            residual=frame["residual"]
            - frame["user"].map(self.user_bias_).fillna(0.0)
        )
        self.item_bias_ = frame.groupby("item")["residual"].mean().to_dict()
        return self

    def predict(self, user: int, item: int) -> float:
        """Global mean plus whichever of the two biases are known."""
        raw = (
            self.global_mean_
            + float(self.user_bias_.get(int(user), 0.0))
            + float(self.item_bias_.get(int(item), 0.0))
        )
        return clip_rating(raw)


class ScoreModelPredictor:
    """Adapter: read a rating prediction out of a ranking model.

    Only for models whose ``score`` is on the rating scale (user-kNN
    and item-kNN in this project - see the module docstring for why
    popularity and content scores are excluded). The model's score
    vector is fetched once per user and cached, so evaluating a full
    test frame costs one ``score`` call per user, not per row.
    Predictions are clipped to [1, 5].
    """

    def __init__(self, model) -> None:
        """Store the ranking model to adapt (fitted in ``fit``)."""
        self.model = model
        self._score_cache: dict[int, np.ndarray] = {}

    def fit(self, train: pd.DataFrame) -> "ScoreModelPredictor":
        """Fit the wrapped model and clear any stale score cache."""
        self.model.fit(train)
        self._score_cache = {}
        return self

    def predict(self, user: int, item: int) -> float:
        """The wrapped model's score for (user, item), clipped to [1, 5]."""
        user = int(user)
        if user not in self._score_cache:
            self._score_cache[user] = self.model.score(user)
        return clip_rating(self._score_cache[user][int(item)])


def evaluate_predictor(predictor, test: pd.DataFrame) -> dict:
    """Score one fitted predictor on a holdout frame.

    Returns RMSE, MAE, signed bias and the number of test rows.
    An empty test frame is a caller error, not a zero: a table row
    built on no predictions would look like a result.
    """
    if len(test) == 0:
        raise ValueError("cannot evaluate a predictor on an empty test frame")
    errors = np.array(
        [
            predictor.predict(int(u), int(i)) - float(r)
            for u, i, r in zip(test["user"], test["item"], test["rating"])
        ],
        dtype=np.float64,
    )
    return {
        "rmse": rmse(errors),
        "mae": mae(errors),
        "bias": float(np.mean(errors)),
        "n_predictions": int(len(errors)),
    }


def default_predictors() -> dict:
    """The Day 12 predictor set, floor first.

    The two kNN rows use the constructor defaults Days 8-10 measured
    (n_neighbors=20); Day 11's sweep finding - item-kNN prefers a
    small neighbourhood for *ranking* - is a ranking result, and
    whether it transfers to rating error is a question this table
    can be re-run to answer, not an assumption baked in here.
    """
    return {
        "global_mean": GlobalMeanPredictor(),
        "user_mean": UserMeanPredictor(),
        "item_mean": ItemMeanPredictor(),
        "bias": BiasPredictor(),
        "user_knn": ScoreModelPredictor(UserKNNRecommender(n_neighbors=20)),
        "item_adjusted": ScoreModelPredictor(
            ItemKNNRecommender(n_neighbors=20, similarity="adjusted_cosine")
        ),
    }


def compare_predictors(
    predictors: dict,
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> pd.DataFrame:
    """Fit each predictor on ``train`` and return its error table.

    Rows keep the caller's order, floor first, matching the ranking
    harness's convention in ``compare_baselines.compare_models``.
    """
    rows = {}
    for name, predictor in predictors.items():
        predictor.fit(train)
        rows[name] = evaluate_predictor(predictor, test)
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "model"
    return table


def rating_and_ranking(
    train: pd.DataFrame,
    test: pd.DataFrame,
    k: int = 10,
) -> pd.DataFrame:
    """One table with rating error and ranking precision side by side.

    Every row carries RMSE/MAE/bias from :func:`compare_predictors`.
    The two kNN rows also carry Precision@K / Recall@K from the
    Day 3 ranking harness, computed from the same fitted models the
    adapter wrapped, so both numbers describe the same model state.
    Mean/bias rows get NaN ranking cells: a constant-per-user or
    constant-per-item number is not a ranking model, and printing a
    precision for it would imply a list it never produced.
    """
    predictors = default_predictors()
    table = compare_predictors(predictors, train, test)
    n_items = int(max(train["item"].max(), test["item"].max())) + 1
    table["precision@k"] = np.nan
    table["recall@k"] = np.nan
    for name in ("user_knn", "item_adjusted"):
        model = predictors[name].model
        ranking = evaluate_model(model, test, n_items=n_items, k=k)
        table.loc[name, "precision@k"] = ranking["precision@k"]
        table.loc[name, "recall@k"] = ranking["recall@k"]
    popularity = PopularityRecommender().fit(train)
    ranking = evaluate_model(popularity, test, n_items=n_items, k=k)
    table.loc["popularity (ranking only)", "precision@k"] = ranking["precision@k"]
    table.loc["popularity (ranking only)", "recall@k"] = ranking["recall@k"]
    return table


def format_table(table: pd.DataFrame, k: int) -> str:
    """Render the combined rating + ranking table as plain text."""
    header = (
        f"{'model':<26} {'RMSE':>8} {'MAE':>8} {'Bias':>8} "
        f"{'P@' + str(k):>8} {'R@' + str(k):>8} {'n':>7}"
    )
    lines = ["Rating prediction + ranking", "---------------------------", header]
    for name, row in table.iterrows():
        rmse_s = f"{row['rmse']:>8.4f}" if pd.notna(row["rmse"]) else f"{'-':>8}"
        mae_s = f"{row['mae']:>8.4f}" if pd.notna(row["mae"]) else f"{'-':>8}"
        bias_s = f"{row['bias']:>8.4f}" if pd.notna(row["bias"]) else f"{'-':>8}"
        p_s = (
            f"{row['precision@k']:>8.4f}"
            if pd.notna(row["precision@k"])
            else f"{'-':>8}"
        )
        r_s = (
            f"{row['recall@k']:>8.4f}" if pd.notna(row["recall@k"]) else f"{'-':>8}"
        )
        n_s = (
            f"{int(row['n_predictions']):>7}"
            if pd.notna(row["n_predictions"])
            else f"{'-':>7}"
        )
        lines.append(f"{name:<26} {rmse_s} {mae_s} {bias_s} {p_s} {r_s} {n_s}")
    return "\n".join(lines)


def main() -> None:
    """Print the combined rating-prediction and ranking table."""
    config = parse_args(description=__doc__)
    print(config.describe())
    _ratings, train, test, _user_prefs, _item_topics = build_dataset(config)
    table = rating_and_ranking(train, test, k=config.k)
    print(format_table(table, k=config.k))
    print(
        "\nReading: RMSE/MAE measure how close a predicted rating is; "
        "P@K measures\nwhether held-out items reach the top of the list. "
        "A model can win one\nand lose the other - Day 13 takes up the "
        "sparse users whose few ratings\nmake both numbers noisy."
    )


if __name__ == "__main__":
    main()
