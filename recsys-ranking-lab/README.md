# recsys-ranking-lab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/deepthikn91-tech/ai-ml-portfolio-projects/blob/main/recsys-ranking-lab/run_in_colab.ipynb)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/deepthikn91-tech/ai-ml-portfolio-projects)

Codespaces opens the whole repo - cd into this folder and follow the Run steps below.

A recommendation system built from scratch in Python: synthetic interaction
data with known ground-truth preferences, collaborative filtering, matrix
factorization, a learning-to-rank style re-ranking stage, and a proper
ranking evaluation suite (Precision@K, Recall@K, NDCG@K, MAP, coverage).

This is a personal portfolio project by Deepthi K, built in public over 30
days (Dec 15, 2026 - Jan 14, 2027) with one commit per day. It is a learning
and demonstration project, not production work experience.

## Why synthetic data

No external dataset downloads: `data.py` generates user-item interactions
from a latent topic model, so the true preference structure is known and
every model's job is measurable - recover the preferences well enough that
held-out items rank at the top. Users get Dirichlet preference vectors over
12 topics, items get topic mixes plus Zipf-distributed popularity, and
ratings are derived from the resulting affinity plus noise.

## Architecture

```
data.py       synthetic interaction generator + per-user train/test split
stats.py      interaction statistics + split health report (Day 2)
tests/        data validation tests for the generator and split (Day 2)
              + model, cold-start and config tests (Days 3-6)
              + docstring guard for every public symbol (Day 7)
              + user-kNN tests (Day 8)
              + item-kNN + sparsification tests (Day 9)
              + similarity-variant tests (Day 10)
              + neighbourhood-sweep tests (Day 11)
              + rating-prediction tests (Day 12)
              + shrinkage / sparse-user tests (Day 13)
models.py     BaseRecommender interface + popularity baseline (Day 1)
              + random and most-recent baselines (Day 3)
              + content-based recommender on item topic vectors (Day 4)
              + user-based kNN CF, cosine similarity (Day 8)
              + item-based kNN CF, top-k sparsified cosine (Day 9)
              + item-kNN similarity variants: Pearson and adjusted
                cosine, signed, sparsified by absolute value (Day 10)
              -> SVD factorization (Week 3)
compare_baselines.py  baseline comparison harness - P@K, R@K, hit rate,
              coverage for any model set on a shared split (Day 3)
compare_content.py  content-based vs baselines on the same harness,
              plus an oracle ceiling probe using true prefs (Day 4)
config.py     shared RunConfig + argparse flags + dataset builder
              used by every entry point (Day 6)
cold_start.py confidence-blended popularity fallback for sparse/new
              users, content placement for new items, onboarding
              seed-rating profiles (Day 5)
compare_knn.py  user-kNN vs baselines on the same harness (Day 8)
compare_item_knn.py  item-kNN vs user-kNN and baselines on the
              same harness (Day 9)
compare_similarity.py  item-kNN similarity variants (cosine,
              Pearson, adjusted cosine) vs popularity and user-kNN
              on the same harness (Day 10)
sweep_knn.py  neighbourhood-size sweep (1, 5, 10, 20, 40, 80) for
              user-kNN and item-kNN (adjusted cosine), with the
              best size per model (Day 11)
rating_prediction.py  RMSE/MAE/bias for rating-scale predictors
              (global/user/item mean, user+item bias, user-kNN and
              item-kNN via a score adapter) alongside ranking P@K
              for the same fitted models (Day 12)
shrinkage.py  similarity shrinkage sweep (beta 0-100, both kNN
              axes; factor n_co/(n_co+beta) now a `shrinkage`
              argument on both kNN models) plus a sparse-user
              table truncating every user to 3/5/10/24 train
              ratings, raw vs shrunk (Day 13)
compare_cold_start.py  warmth simulation (keep 0/1/3/5 interactions
              for sampled users): popularity vs raw content vs the
              Day 5 blended wrapper (Day 5)
ranking.py    score blending + MMR diversification (Week 3)
evaluate.py   Precision@K, Recall@K, NDCG@K, MAP, coverage (Week 4)
main.py       end-to-end run printing the model comparison table (Week 4)
```

Every model shares one interface - `fit(train)`, `score(user)`,
`recommend(user, n)` - so models are interchangeable behind the ranking
stage and the evaluator.

## How to run

```bash
pip install -r requirements.txt   # numpy and pandas only
python main.py                    # Day 1: data + popularity baseline
python stats.py                   # Day 2: dataset + split statistics report
python compare_baselines.py       # Day 3: baseline comparison table
python compare_content.py         # Day 4: content-based vs baselines + oracle
python compare_cold_start.py      # Day 5: cold-start warmth simulation
python compare_knn.py             # Day 8: user-kNN vs baselines
python compare_item_knn.py        # Day 9: item-kNN vs user-kNN + baselines
python compare_similarity.py      # Day 10: item-kNN similarity variants
python sweep_knn.py               # Day 11: neighbourhood-size sweep
python rating_prediction.py       # Day 12: RMSE/MAE alongside ranking
python shrinkage.py               # Day 13: shrinkage sweep + sparse users
python compare_baselines.py --users 100 --items 80 --seed 7 --k 5
                                  # Day 6: any script takes --users/
                                  # --items/--topics/--interactions-per-user/
                                  # --seed/--split-seed/--test-fraction/--k
python -m unittest discover -s tests -v   # Day 2-13: validation + model tests
```

## Baseline snapshot (Day 3, default seed, K = 10)

| model | P@10 | R@10 | Hit@10 | Cov@10 |
|---|---|---|---|---|
| random | 0.0360 | 0.0600 | 0.3233 | 0.0750 |
| most_recent | 0.0340 | 0.0567 | 0.2967 | 0.1300 |
| popularity | 0.1033 | 0.1722 | 0.7233 | 0.1000 |

Popularity scores about 2.9x the random floor on Precision@10 - the
reference every personalized model from Week 2 on must beat. Most-recent
lands at the random floor, as expected: the generator carries no
timestamp, so recency here is train-stream order (an item's last
appearance position), and that order holds no preference signal. Two
honesty notes: random scores are drawn once in `fit`, so coverage is
low because every user sees the same random ordering minus seen items;
and coverage is low for all three baselines because each serves one
global list - personalization is what widens catalog coverage.

## Content-based snapshot (Day 4, default seed, K = 10)

| model | P@10 | R@10 | Hit@10 | Cov@10 |
|---|---|---|---|---|
| popularity | 0.1033 | 0.1722 | 0.7233 | 0.1000 |
| content_based | 0.0323 | 0.0539 | 0.2967 | 0.8500 |
| oracle_prefs (ceiling probe) | 0.0413 | 0.0689 | 0.3533 | 0.9000 |

Day 4's result is a negative one, reported as measured: the first
personalized model does **not** beat popularity on Precision@10. The
oracle row is the diagnostic that matters - scoring with the
generator's *true* user preference vectors (which no fitted model can
access) still reaches only 0.0413, because held-out interactions were
sampled with a popularity bias that topic vectors carry no
information about, and the dense Dirichlet topic mixes give a topic
affinity spread (std ~0.03) that is small next to the rating noise.
So the shortfall is in the signal, not mainly in profile estimation.
What content-based does deliver is personalization: coverage rises
from 0.1000 to 0.8500 of the catalog. The fix this points to is
blending topic and popularity/collaborative signals, which is Week
3's learning-to-rank stage - not a better profile estimator.

## Cold-start snapshot (Day 5, default seed, K = 10)

Warmth simulation: 100 sampled users keep only the first m of their
train interactions; metrics run over all test users, so the effect is
diluted by the warm majority and rows compare strategies, not warmth
levels in absolute terms.

| keep | model | P@10 | R@10 | Cov@10 |
|---|---|---|---|---|
| 0 | popularity | 0.0957 | 0.1594 | 0.0950 |
| 0 | content_raw | 0.0530 | 0.0883 | 0.7950 |
| 0 | cold_start | 0.0597 | 0.0994 | 0.7750 |
| 1 | cold_start | 0.0593 | 0.0989 | 0.7750 |
| 3 | cold_start | 0.0593 | 0.0989 | 0.7750 |
| 5 | content_raw | 0.0333 | 0.0556 | 0.8750 |
| 5 | cold_start | 0.0560 | 0.0933 | 0.8100 |

The blended wrapper beats the raw content model on Precision@10 at
every warmth level (e.g. 0.0597 vs 0.0530 at keep=0, 0.0560 vs 0.0333
at keep=5) while keeping most of its coverage advantage over
popularity (0.78-0.81 vs 0.095). It still does not beat popularity on
precision - Day 4's finding stands: on this generator the topic
signal is weak next to the popularity bias, and blending limits the
damage rather than reversing it. Two honesty notes: the default
split has **zero** cold items (the generator is dense enough that
every item appears in train), so the new-item placement path is
verified by unit tests on hand-built sparse data, not by this table;
and a new user's very first list is popularity unless they provide
onboarding seed ratings, which is the correct default - there is no
personal signal to invent.

## Config snapshot (Day 6)

Day 6 adds `config.py`: one frozen `RunConfig` (data size, both seeds,
split fraction, K) with validation, the same argparse flags on every
script, and one shared `build_dataset`. Defaults are exactly the
Days 1-5 settings, verified by re-running the baseline harness with
no flags: it reproduces the Day 3 table digit for digit (random
0.0360, most-recent 0.0340, popularity 0.1033 on P@10). A non-default
run shows why the flags matter: at 100 users / 80 items / seed 7 /
K = 5, most-recent jumps to 0.1100 (vs 0.0340 at the default size) -
with a smaller catalog the train-stream order carries more accidental
signal, a sensitivity the hard-coded runs could never have surfaced.
Invalid configs (`--k 0`, more interactions per user than items, a
test fraction outside (0, 1)) are rejected with the reason before any
data is generated, never silently clamped.

## Week 1 summary (Day 7)

Cleanup day, no new models: every public class, function and method
in the source modules now carries a docstring, and
`tests/test_docs.py` guards that standard - a new public symbol
without a docstring fails the suite by name. 69 tests pass, and the
cleanup is verified behaviour-neutral: the no-flag baseline harness
still reproduces the Day 3 table digit for digit (random 0.0360,
most-recent 0.0340, popularity 0.1033 on P@10).

What Week 1 established, in one place:

| finding | day | evidence |
|---|---|---|
| Popularity is a real reference, not a strawman | 3 | P@10 0.1033, ~2.9x the random floor (0.0360) |
| Recency carries no signal on this generator | 3 | most-recent P@10 0.0340, at the random floor |
| Topic-only personalization cannot beat popularity here | 4 | content P@10 0.0323; oracle with true prefs only 0.0413; coverage 0.85 vs 0.10 |
| Cold-start blending limits damage, does not reverse it | 5 | blended beats raw content at every warmth level, still below popularity on precision |
| One shared config keeps runs comparable | 6 | defaults reproduce Day 3 exactly; a smaller catalog exposes a recency sensitivity (P@5 0.1100) |

The open problem Week 2 inherits is precise: no Week 1 model beats
popularity on precision, and Day 4's oracle probe says the missing
signal is not in the topics - it is in the interaction patterns
themselves. That is exactly what collaborative filtering reads, so
user-based kNN (Day 8) is the first real test of whether anything
here can clear 0.1033.

## User-kNN snapshot (Day 8, default seed, K = 10)

| model | P@10 | R@10 | Hit@10 | Cov@10 |
|---|---|---|---|---|
| popularity | 0.1033 | 0.1722 | 0.7233 | 0.1000 |
| user_knn (k=20) | 0.0953 | 0.1589 | 0.6700 | 0.5350 |

Day 8 is the first collaborative model, and the honest result is
close but not a win: user-kNN reaches P@10 0.0953 against
popularity's 0.1033 - far above the topic-only content model
(0.0323) and the oracle topic ceiling (0.0413), which confirms
Week 1's diagnosis that the interaction patterns carry signal the
topics do not. It does not yet clear popularity, and it trades
some precision for personalization (coverage 0.5350 vs 0.1000).
The levers the roadmap already queues for this gap are item-based
kNN (Day 9), similarity variants (Day 10), the neighbourhood-size
sweep (Day 11) and shrinkage for sparse users (Day 13) - reported
as they land, not promised in advance.

## Item-kNN snapshot (Day 9, default seed, K = 10)

| model | P@10 | R@10 | Hit@10 | Cov@10 |
|---|---|---|---|---|
| popularity | 0.1033 | 0.1722 | 0.7233 | 0.1000 |
| user_knn (k=20) | 0.0953 | 0.1589 | 0.6700 | 0.5350 |
| item_knn (k=20, sparsified) | 0.0357 | 0.0594 | 0.3200 | 1.0000 |

Day 9 is a second honest negative, and a sharper one than Day 4:
item-based kNN with plain cosine on raw ratings lands at the
random floor (P@10 0.0357 vs random 0.0360), far below user-kNN on
the same split. The mechanism is visible in the design, not hidden
by it: ratings are all positive, so raw item-item cosines are high
for almost every pair, and a score built as the weighted average of
a user's own ratings over an item's neighbours collapses toward
that user's mean - the ordering that remains is mostly noise. What
the model does deliver is total personalization: coverage is
1.0000, every catalog item surfaces for someone. User-kNN avoided
this collapse by centring each user's ratings on their own mean
before computing similarity and predictions, which is exactly the
difference Day 10's similarity variants (Pearson, adjusted cosine -
both centred forms) are queued to test on the item axis. The
sparsification itself is verified separately by unit tests: at
most k non-zero similarities per item, zero diagonal, and with
k=1 on the generated data most dense entries are dropped.

## Similarity-variant snapshot (Day 10, default seed, K = 10)

| model | P@10 | R@10 | Hit@10 | Cov@10 |
|---|---|---|---|---|
| popularity | 0.1033 | 0.1722 | 0.7233 | 0.1000 |
| user_knn (k=20, cosine) | 0.0953 | 0.1589 | 0.6700 | 0.5350 |
| item_knn cosine (k=20) | 0.0357 | 0.0594 | 0.3200 | 1.0000 |
| item_knn Pearson (k=20) | 0.0403 | 0.0672 | 0.3467 | 0.9950 |
| item_knn adjusted cosine (k=20) | 0.0687 | 0.1144 | 0.5367 | 0.9600 |

Day 10 tests Day 9's diagnosis head-on: was plain cosine's collapse
caused by missing centring, and if so, centring on which axis? The
answer is split. Adjusted cosine - centring each rating on the
*user's* mean before comparing items - nearly doubles item-kNN
precision (0.0357 to 0.0687) and lifts hit rate from 0.3200 to
0.5367, confirming that per-user rating scale was most of the noise:
it is the same centring that made user-kNN work, applied on the
other axis. Pearson - centring on each *item's* mean - barely moves
(0.0403): it removes an item's average-rating offset, but the score
is a weighted average of one user's own ratings, so what corrupts
it is that user's scale, not the items' offsets. Neither variant
beats popularity (0.1033) or user-kNN (0.0953), and coverage stays
near-total for all three item variants - centring fixes much of the
item axis's precision problem, not all of it. Two implementation
notes: both centred variants keep signed similarities (a strong
negative is evidence, and sparsification ranks by absolute value),
and both use the vectorised norm over all users rather than
co-raters only - the simplification is documented in the model
docstring, not hidden.

## Neighbourhood sweep snapshot (Day 11, default seed, K = 10)

| model | neigh | P@10 | R@10 | Hit@10 | Cov@10 |
|---|---|---|---|---|---|
| popularity | - | 0.1033 | 0.1722 | 0.7233 | 0.1000 |
| user_knn | 1 | 0.0460 | 0.0767 | 0.3867 | 0.9150 |
| user_knn | 5 | 0.0637 | 0.1061 | 0.4967 | 0.9000 |
| user_knn | 10 | 0.0847 | 0.1411 | 0.6333 | 0.7650 |
| user_knn | 20 | 0.0953 | 0.1589 | 0.6700 | 0.5350 |
| user_knn | 40 | 0.0997 | 0.1661 | 0.6933 | 0.2650 |
| user_knn | 80 | 0.1020 | 0.1700 | 0.7000 | 0.1750 |
| item_adjusted | 1 | 0.0730 | 0.1217 | 0.5433 | 0.7050 |
| item_adjusted | 5 | 0.0873 | 0.1456 | 0.6367 | 0.9300 |
| item_adjusted | 10 | 0.0817 | 0.1361 | 0.6033 | 0.9450 |
| item_adjusted | 20 | 0.0687 | 0.1144 | 0.5367 | 0.9600 |
| item_adjusted | 40 | 0.0700 | 0.1167 | 0.5400 | 0.9350 |
| item_adjusted | 80 | 0.0680 | 0.1133 | 0.5100 | 0.9700 |

Day 11 sweeps the one number Days 8-10 took on faith (k = 20), and
the two axes answer oppositely. User-kNN improves monotonically
with neighbourhood size - 0.0460 at k = 1 to 0.1020 at k = 80 -
but never beats popularity (0.1033), and the mechanism is visible
in coverage: as the neighbourhood widens past a quarter of all
users, coverage collapses from 0.9150 to 0.1750, toward
popularity's own 0.1000. Averaging more neighbours buys precision
here by becoming *less* personal, not by finding better neighbours
- the gain is variance reduction on the way to the crowd average.
Item-kNN (adjusted cosine) peaks early instead: best at k = 5
(0.0873, well above its k = 20 value of 0.0687), then flat to
slightly declining, with coverage near-total at every size. For
items, a short neighbour list is the signal and a long one dilutes
it - the opposite sensitivity. Practical consequence, recorded not
promised: the defaults going forward should differ by axis
(user-kNN large, item-kNN small), and neither axis at any size
swept beats popularity on precision on this generator. Plain item
cosine was not swept: Day 10 diagnosed its failure as centring,
not neighbourhood size.

## Rating-prediction snapshot (Day 12, default seed, K = 10)

| model | RMSE | MAE | Bias | P@10 | R@10 |
|---|---|---|---|---|---|
| global_mean | 0.8363 | 0.6441 | +0.0081 | - | - |
| user_mean | 0.8557 | 0.6526 | +0.0081 | - | - |
| item_mean | 0.6099 | 0.4578 | +0.0117 | - | - |
| bias (user + item) | 0.6278 | 0.4809 | +0.0112 | - | - |
| user_knn (k=20) | 0.7799 | 0.6014 | +0.0301 | 0.0953 | 0.1589 |
| item_adjusted (k=20) | 1.2441 | 1.0208 | -0.8660 | 0.0687 | 0.1144 |
| popularity (ranking only) | - | - | - | 0.1033 | 0.1722 |

Day 12 adds the rating axis, and it reorders the field. The best
rating predictor is the simplest personalized-free one: an item's
own train mean (RMSE 0.6099) beats the user+item bias model
(0.6278), user-kNN (0.7799) and even the global mean by a wide
margin - on this generator an item's average rating carries real
information about its next rating (the affinity-to-rating mapping
is global, so broadly liked items are liked again), while a *user's*
mean carries almost none: user_mean is slightly worse than the
global mean (0.8557 vs 0.8363), because a user's train mean mostly
records which items they happened to sample, not a generosity
trait, and adding that noisy user bias is also why the bias model
trails item_mean alone. The sharpest result is item-kNN with
adjusted cosine: a usable ranking score (P@10 0.0687, Day 10) that
is a badly calibrated rating - RMSE 1.2441 with bias -0.8660,
because its signed-similarity weighted average systematically
shrinks scores below the rating scale. Ranking and rating are
different claims about a number, and this table is the proof
inside one project: popularity and content scores are therefore
not given RMSEs at all (their scores never claimed to be ratings),
and no model here wins both axes - item_mean has no ranking,
user-kNN is second on rating among personalized models and second
on ranking, popularity still leads ranking alone.

## Shrinkage + sparse-user snapshot (Day 13, default seed, K = 10)

Shrinkage sweep (user-kNN at k = 20, item-kNN adjusted cosine at
its Day 11 neighbourhood k = 5):

| model | beta | P@10 | R@10 | Cov@10 |
|---|---|---|---|---|
| popularity | - | 0.1033 | 0.1722 | 0.1000 |
| user_knn | 0 | 0.0953 | 0.1589 | 0.5350 |
| user_knn | 5 | 0.0970 | 0.1617 | 0.5350 |
| user_knn | 10 | 0.0983 | 0.1639 | 0.5050 |
| user_knn | 25 | 0.0977 | 0.1628 | 0.5250 |
| user_knn | 100 | 0.0953 | 0.1589 | 0.5350 |
| item_adjusted | 0 | 0.0873 | 0.1456 | 0.9300 |
| item_adjusted | 5 | 0.0893 | 0.1489 | 0.7200 |
| item_adjusted | 10 | 0.0830 | 0.1383 | 0.6800 |
| item_adjusted | 100 | 0.0740 | 0.1233 | 0.6550 |

Sparse users (every user truncated; shrunk = beta 25, fixed in
advance, not the sweep's winner):

| keep | popularity | user_knn raw | user_knn shrunk |
|---|---|---|---|
| 3 | 0.0800 | 0.0430 | 0.0430 |
| 5 | 0.0867 | 0.0600 | 0.0583 |
| 10 | 0.0900 | 0.0667 | 0.0713 |
| 24 (full) | 0.1033 | 0.0953 | 0.0977 |

Day 13's result is small, real, and bounded. Shrinkage does help
where there is enough data for co-rating counts to differ: user-kNN
peaks at beta = 10 (0.0983 vs 0.0953 unshrunk) and item-kNN at
beta = 5 (0.0893 vs 0.0873), and heavier shrinkage hands the gains
back (item-kNN falls to 0.0740 at beta = 100, its coverage dropping
0.93 to 0.66 as mid-support similarities are zeroed out of the
top-k). But no beta on either axis beats popularity (0.1033). The
sparse table shows why the technique cannot rescue thin users:
at keep = 3 the shrunk model is *identical* to raw (0.0430) -
when every pair has one or two co-ratings the factor is nearly
uniform, so the ranking barely moves - at keep = 5 it is slightly
worse (0.0583 vs 0.0600), and only from keep = 10 up does it earn
its keep (0.0713 vs 0.0667). Meanwhile the sparse regime itself is
brutal for everyone: at keep = 3 even popularity drops to 0.0800,
because its counts are estimated from the same thinned train.
Shrinkage reweights evidence; it does not create it - the honest
fixes for sparse users remain the Day 5 ones (fall back, blend,
ask for seed ratings), with shrinkage as a mild correction once
some history exists.

## Dataset snapshot (Day 2, default seed)

300 users x 200 items, 9,000 interactions, density 0.1500. Ratings skew
low (mean 2.24) because affinities are min-max scaled before rating
quantization. Popularity is genuinely long-tailed: per-item counts run
22-202, the top 10% of items take 21.1% of interactions, and the
item-count Gini is 0.193 - concentrated enough for the popularity
baseline to be a real reference, not a strawman. The split holds out
exactly 20% per user with zero overlapping user-item pairs.

## Design choices

- **numpy/pandas only.** The point is to show the math directly (cosine
  neighborhoods, truncated SVD) instead of hiding it inside a framework.
- **Bayesian-smoothed popularity baseline.** A raw "most rated" list is a
  weak baseline; smoothing low-count items toward a neutral rating makes
  the baseline honest, so beating it means something.
- **Per-user holdout split.** Each user keeps most interactions in train
  and a random slice in test, so ranking metrics reflect personalization
  rather than global popularity leakage.

## 30-day build roadmap

### Week 1 (Dec 15-21): Data + baselines
- [x] Day 1: Project scaffold, synthetic data generator, popularity baseline, roadmap
- [x] Day 2: Data validation tests and interaction statistics report
- [x] Day 3: Random and most-recent baselines; baseline comparison harness
- [x] Day 4: Content-based recommender using item topic vectors
- [x] Day 5: Cold-start handling (new user / new item fallbacks)
- [x] Day 6: Config-driven runs (argparse flags for data size, seed, K)
- [x] Day 7: Week 1 cleanup, docstrings, README update

### Week 2 (Dec 22-28): Collaborative filtering
- [x] Day 8: User-based kNN with cosine similarity
- [x] Day 9: Item-based kNN with top-k similarity sparsification
- [x] Day 10: Similarity variants (Pearson, adjusted cosine) compared
- [x] Day 11: Neighborhood size (k) sweep and sensitivity notes
- [x] Day 12: Rating prediction (RMSE/MAE) alongside ranking output
- [x] Day 13: Handling sparse users and similarity shrinkage
- Day 14: Week 2 cleanup and intermediate results table

### Week 3 (Dec 29 - Jan 4): Matrix factorization + ranking
- Day 15: SVD matrix factorization (numpy truncated SVD)
- Day 16: Latent factor count sweep; factor interpretability notes
- Day 17: Score blending across models (linear learning-to-rank stage)
- Day 18: Blend weight tuning on a validation split
- Day 19: MMR diversification re-ranking
- Day 20: Popularity-bias and long-tail analysis of the blended ranker
- Day 21: Week 3 cleanup and intermediate results table

### Week 4 (Jan 5-11): Evaluation suite
- Day 22: evaluate.py - Precision@K and Recall@K
- Day 23: NDCG@K and MAP
- Day 24: Catalog coverage and novelty metrics
- Day 25: Full model comparison table in main.py
- Day 26: K-sensitivity analysis (K = 5, 10, 20, 50)
- Day 27: Error analysis - where each model fails, per user segment
- Day 28: Reproducibility pass (fixed seeds, deterministic output)

### Final days (Jan 12-14): Polish and docs
- Day 29: README final pass - results, design trade-offs, limitations
- Day 30: Interview talking points, code cleanup, v1.0 tag

## Interview talking points (growing with the project)

- Why a popularity baseline still matters: it is the reference every
  personalized model must beat, and with smoothing it is not a strawman.
- Why build the comparison harness before the models: a harness written
  after a model exists gets tuned to flatter it; Day 3's table (random
  0.036, most-recent 0.034, popularity 0.103 on P@10) was fixed before
  any personalized model was written.
- Why ranking metrics (NDCG, MAP) instead of only RMSE: users see ordered
  lists, so position-discounted metrics match the actual product surface.
- Why an oracle ceiling probe belongs in an evaluation: when a model
  underperforms, scoring with the ground-truth preferences separates
  "the estimator is weak" from "the features cannot carry the signal" -
  Day 4's content-based model failed the second way, not the first.
- The two-stage design (candidate generation, then ranking) mirrors how
  production recommenders separate recall from precision.
- Why one shared config beats per-script flags: five scripts that
  each parse their own arguments drift - one defaults to seed 42, another
  to K = 20 - and their tables stop being comparable without anyone
  noticing. Day 6's defaults reproducing the Day 3 table exactly is the
  regression test for that.
- Why cold-start is a blending problem, not a special case: a user
  with two ratings has a profile, it is just mostly noise. Day 5's
  confidence weight (n / (n + 5)) makes trust continuous - popularity
  at zero history, half-and-half at five interactions - instead of a
  hard switch that flips behaviour the day a threshold is crossed.
- Why user-kNN is the right first collaborative model: it is the
  simplest model that reads interaction patterns directly - no
  training loop, no latent factors to tune - so its Day 8 result
  (P@10 0.0953, close to popularity's 0.1033 and far above the
  topic ceiling of 0.0413) isolates what the interaction signal
  itself is worth before Week 3 adds factorization on top of it.
- Why plain cosine fails on the item axis here: with all-positive
  ratings, uncentred item-item cosines are high for nearly every
  pair, so the weighted-average score collapses toward each user's
  mean and the ranking is noise (Day 9: P@10 0.0357, the random
  floor, at coverage 1.0000). Centring is not a refinement - on
  this data it is the difference between signal and no signal,
  which is why Day 10 compares centred similarity variants.
- Why centring axis matters more than centring itself: Day 10's
  two centred variants differ only in what the mean is taken over,
  and they land far apart - adjusted cosine (user-mean centring)
  nearly doubles item-kNN precision to 0.0687, Pearson (item-mean
  centring) reaches only 0.0403. The score is an average of one
  user's ratings, so removing that user's scale is the fix;
  removing items' average offsets is not. "Use Pearson" is not a
  complete answer to "should we centre?" - the axis is the answer.
- Why a hyperparameter sweep can indict the hyperparameter's
  premise: user-kNN's precision rises monotonically as the
  neighbourhood grows to 80 of 300 users (P@10 0.0460 to 0.1020),
  but coverage collapses toward popularity's as it does (0.9150
  to 0.1750, vs popularity's 0.1000) - the sweep shows the model
  improving by becoming less personal, which is a finding about
  the signal (neighbour agreement is weak and noisy here), not a
  tuning win. Item-kNN peaks at k = 5 instead (0.0873), so "the
  right k" is per-axis, and reporting only the best row of a sweep
  without the coverage column would have hidden all of this.
- Why a ranking score is not a rating prediction: Day 12 puts
  both axes on one table and they disagree - item-mean is the best
  rating predictor (RMSE 0.6099) and produces no ranking at all,
  while item-kNN's adjusted-cosine score ranks at P@10 0.0687 yet
  predicts ratings at RMSE 1.2441 with a -0.866 bias, because a
  signed weighted average is an ordering device, not a calibrated
  estimate. Computing RMSE for a score that never claimed to be a
  rating (popularity's smoothed log-count, a topic dot product)
  measures a unit mismatch, not accuracy - so those rows are
  honestly blank.
- Why shrinkage is a correction, not a rescue: Day 13's factor
  n_co/(n_co+beta) helps exactly where co-rating counts can
  separate signal from luck (user-kNN 0.0953 to 0.0983 at
  beta = 10) and does literally nothing at keep = 3 ratings per
  user, where every pair's count is 1-2 and the factor is nearly
  uniform. A technique whose mechanism is "trust well-supported
  estimates more" has nothing to work with when nothing is
  well-supported - which is why sparse users get fallbacks and
  blending (Day 5), and shrinkage only polishes the warm regime.
- Why cleanup gets its own day, with a guard test: docstrings written
  in Week 1 are cheap because the design decisions are still fresh;
  written in Week 4 they would be archaeology. Day 7's
  `test_docs.py` turns "we document public APIs" from an intention
  into a failing test, and the behaviour-neutral check (Day 3's table
  reproduced exactly after the pass) is the proof the cleanup did
  not smuggle in a behaviour change.
