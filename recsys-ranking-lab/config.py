"""Config-driven runs (Day 6).

Until Day 5 every script in this project hard-coded the same dataset:
300 users, 200 items, seed 42, K = 10. That made the README tables
reproducible, but it also meant no script could answer the obvious
follow-up questions - does the popularity gap survive a bigger catalog?
a different seed? a longer list? - without editing source.

Day 6 gives every entry point one shared configuration:

* :class:`RunConfig` - a frozen dataclass holding the data size, both
  seeds, the split fraction, and K, with validation in
  ``__post_init__`` so an impossible run (K = 0, a test fraction of 1,
  more interactions per user than items exist) fails with a clear
  message before any data is generated,
* :func:`add_arguments` / :func:`parse_args` - the same argparse flags
  on every script (``--users``, ``--items``, ``--topics``,
  ``--interactions-per-user``, ``--seed``, ``--split-seed``,
  ``--test-fraction``, ``--k``), so a command line means the same thing
  in ``main.py``, ``stats.py`` and the three comparison scripts,
* :func:`build_dataset` - the one place that turns a config into
  ratings + train/test split, so the scripts cannot drift apart in
  how they call the generator.

Defaults are exactly the Days 1-5 settings, so every existing README
table still reproduces with no flags at all.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from data import generate_interactions, train_test_split


@dataclass(frozen=True)
class RunConfig:
    """One run's full specification; defaults reproduce Days 1-5."""

    n_users: int = 300
    n_items: int = 200
    n_topics: int = 12
    interactions_per_user: int = 30
    seed: int = 42
    split_seed: int = 7
    test_fraction: float = 0.2
    k: int = 10

    def __post_init__(self) -> None:
        """Validate ranges; an invalid config fails before data is built."""
        if self.n_users < 1:
            raise ValueError(f"n_users must be >= 1, got {self.n_users}")
        if self.n_items < 1:
            raise ValueError(f"n_items must be >= 1, got {self.n_items}")
        if self.n_topics < 1:
            raise ValueError(f"n_topics must be >= 1, got {self.n_topics}")
        if self.interactions_per_user < 1:
            raise ValueError(
                "interactions_per_user must be >= 1, "
                f"got {self.interactions_per_user}"
            )
        if self.interactions_per_user > self.n_items:
            raise ValueError(
                f"interactions_per_user ({self.interactions_per_user}) "
                f"cannot exceed n_items ({self.n_items}): the generator "
                "samples without replacement"
            )
        if not 0.0 < self.test_fraction < 1.0:
            raise ValueError(
                f"test_fraction must be in (0, 1), got {self.test_fraction}"
            )
        if self.k < 1:
            raise ValueError(f"k must be >= 1, got {self.k}")

    def describe(self) -> str:
        """One-line summary printed by the scripts so a run is self-labelling."""
        return (
            f"config: users={self.n_users} items={self.n_items} "
            f"topics={self.n_topics} per_user={self.interactions_per_user} "
            f"seed={self.seed} split_seed={self.split_seed} "
            f"test_fraction={self.test_fraction} k={self.k}"
        )


def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach the shared run flags to ``parser`` (defaults = RunConfig)."""
    defaults = RunConfig()
    parser.add_argument("--users", type=int, default=defaults.n_users,
                        help="number of synthetic users")
    parser.add_argument("--items", type=int, default=defaults.n_items,
                        help="number of synthetic items")
    parser.add_argument("--topics", type=int, default=defaults.n_topics,
                        help="latent topics in the generator")
    parser.add_argument("--interactions-per-user", type=int,
                        default=defaults.interactions_per_user,
                        help="interactions sampled per user")
    parser.add_argument("--seed", type=int, default=defaults.seed,
                        help="data generator seed")
    parser.add_argument("--split-seed", type=int, default=defaults.split_seed,
                        help="train/test split seed")
    parser.add_argument("--test-fraction", type=float,
                        default=defaults.test_fraction,
                        help="per-user holdout fraction")
    parser.add_argument("--k", type=int, default=defaults.k,
                        help="recommendation list size for metrics")
    return parser


def config_from_namespace(args: argparse.Namespace) -> RunConfig:
    """Build (and thereby validate) a RunConfig from parsed flags."""
    return RunConfig(
        n_users=args.users,
        n_items=args.items,
        n_topics=args.topics,
        interactions_per_user=args.interactions_per_user,
        seed=args.seed,
        split_seed=args.split_seed,
        test_fraction=args.test_fraction,
        k=args.k,
    )


def parse_args(argv: list[str] | None = None,
               description: str = "") -> RunConfig:
    """Parse the shared flags from ``argv`` (or sys.argv) into a RunConfig.

    Invalid values exit through argparse / ValueError with the reason,
    never a silent clamp: a run that quietly used different settings
    than asked would poison every table it produced.
    """
    parser = argparse.ArgumentParser(description=description)
    add_arguments(parser)
    try:
        return config_from_namespace(parser.parse_args(argv))
    except ValueError as exc:
        parser.error(str(exc))
        raise  # unreachable; parser.error exits


def build_dataset(
    config: RunConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Generate ratings and the split for ``config`` in one shared place.

    Returns ``(ratings, train, test, user_prefs, item_topics)``.
    """
    ratings, user_prefs, item_topics = generate_interactions(
        n_users=config.n_users,
        n_items=config.n_items,
        n_topics=config.n_topics,
        interactions_per_user=config.interactions_per_user,
        seed=config.seed,
    )
    train, test = train_test_split(
        ratings, test_fraction=config.test_fraction, seed=config.split_seed
    )
    return ratings, train, test, user_prefs, item_topics
