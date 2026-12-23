"""Tests for the Day 6 shared run configuration (config.py)."""

import unittest

from config import RunConfig, build_dataset, parse_args


class TestRunConfigDefaults(unittest.TestCase):
    def test_defaults_reproduce_days_1_to_5(self):
        cfg = RunConfig()
        self.assertEqual(
            (cfg.n_users, cfg.n_items, cfg.n_topics,
             cfg.interactions_per_user, cfg.seed, cfg.split_seed,
             cfg.test_fraction, cfg.k),
            (300, 200, 12, 30, 42, 7, 0.2, 10),
        )

    def test_config_is_immutable(self):
        cfg = RunConfig()
        with self.assertRaises(Exception):
            cfg.k = 5  # frozen dataclass


class TestRunConfigValidation(unittest.TestCase):
    def test_rejects_non_positive_sizes(self):
        for kwargs in ({"n_users": 0}, {"n_items": 0}, {"n_topics": 0},
                       {"interactions_per_user": 0}, {"k": 0}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                RunConfig(**kwargs)

    def test_rejects_more_interactions_than_items(self):
        with self.assertRaises(ValueError):
            RunConfig(n_items=10, interactions_per_user=11)

    def test_rejects_bad_test_fraction(self):
        for bad in (0.0, 1.0, -0.1, 1.5):
            with self.assertRaises(ValueError, msg=str(bad)):
                RunConfig(test_fraction=bad)


class TestParseArgs(unittest.TestCase):
    def test_no_flags_gives_defaults(self):
        self.assertEqual(parse_args([]), RunConfig())

    def test_flags_map_to_fields(self):
        cfg = parse_args(["--users", "50", "--items", "40", "--topics", "5",
                          "--interactions-per-user", "10", "--seed", "3",
                          "--split-seed", "9", "--test-fraction", "0.25",
                          "--k", "5"])
        self.assertEqual(cfg, RunConfig(n_users=50, n_items=40, n_topics=5,
                                        interactions_per_user=10, seed=3,
                                        split_seed=9, test_fraction=0.25, k=5))

    def test_invalid_flag_value_exits(self):
        with self.assertRaises(SystemExit):
            parse_args(["--k", "0"])

    def test_unknown_flag_exits(self):
        with self.assertRaises(SystemExit):
            parse_args(["--nope", "1"])


class TestBuildDataset(unittest.TestCase):
    def test_small_config_shapes(self):
        cfg = RunConfig(n_users=20, n_items=30, n_topics=4,
                        interactions_per_user=10)
        ratings, train, test, prefs, topics = build_dataset(cfg)
        self.assertEqual(len(ratings), 200)
        self.assertEqual(prefs.shape, (20, 4))
        self.assertEqual(topics.shape, (30, 4))
        self.assertEqual(len(train) + len(test), len(ratings))

    def test_same_config_is_deterministic(self):
        cfg = RunConfig(n_users=15, n_items=25, n_topics=3,
                        interactions_per_user=8)
        a = build_dataset(cfg)
        b = build_dataset(cfg)
        self.assertTrue(a[0].equals(b[0]))
        self.assertTrue(a[1].equals(b[1]))

    def test_different_seed_changes_data(self):
        base = dict(n_users=15, n_items=25, n_topics=3,
                    interactions_per_user=8)
        a = build_dataset(RunConfig(seed=1, **base))
        b = build_dataset(RunConfig(seed=2, **base))
        self.assertFalse(a[0].equals(b[0]))


if __name__ == "__main__":
    unittest.main()
