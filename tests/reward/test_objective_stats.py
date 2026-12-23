# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for the statistics the objective's comparisons use (intervals, p-values, Holm)."""

import importlib.util
import math
import random
import unittest

from life_model_gym.reward.stats import (
    beta_ppf,
    holm,
    max_passing_count,
    paired_interval,
    proportion_interval,
    resolvable_share,
    t_cdf,
    t_ppf,
    welch_interval,
    within_tolerance,
)

HAS_SCIPY = importlib.util.find_spec("scipy") is not None


class TestT(unittest.TestCase):
    def test_known_quantiles(self):
        # Standard table values.
        self.assertAlmostEqual(t_ppf(0.975, 1), 12.7062047, places=5)
        self.assertAlmostEqual(t_ppf(0.975, 7), 2.3646243, places=6)
        self.assertAlmostEqual(t_ppf(0.975, 30), 2.0422725, places=6)
        self.assertAlmostEqual(t_ppf(0.975, float("inf")), 1.9599640, places=6)
        self.assertAlmostEqual(t_ppf(0.025, 7), -2.3646243, places=6)
        self.assertEqual(t_ppf(0.5, 5), 0.0)
        self.assertAlmostEqual(t_cdf(0.0, 3), 0.5)
        with self.assertRaises(ValueError):
            t_ppf(1.0, 3)

    @unittest.skipUnless(HAS_SCIPY, "scipy not installed")
    def test_matches_scipy(self):
        from scipy import stats

        for df in (1, 2, 5, 7, 15, 31, 100, 1000):
            for p in (0.6, 0.9, 0.975, 0.999, 0.99999):
                self.assertAlmostEqual(t_ppf(p, df), stats.t.ppf(p, df), delta=1e-7 * max(1, stats.t.ppf(p, df)))
            for t in (-6.0, -1.3, 0.2, 2.5, 9.0):
                self.assertAlmostEqual(t_cdf(t, df), stats.t.cdf(t, df), places=10)


class TestIntervals(unittest.TestCase):
    def test_paired(self):
        diffs = [1.0, 2.0, 3.0, 4.0]
        interval = paired_interval(diffs)
        half = t_ppf(0.975, 3) * math.sqrt((sum((d - 2.5) ** 2 for d in diffs) / 3) / 4)
        self.assertAlmostEqual(interval.mean, 2.5)
        self.assertAlmostEqual(interval.low, 2.5 - half)
        self.assertAlmostEqual(interval.high, 2.5 + half)
        self.assertTrue(interval.paired)
        self.assertEqual(interval.n, 4)
        self.assertLess(interval.p_value, 0.025)

    def test_degenerate(self):
        flat = paired_interval([0.0] * 3)
        self.assertEqual((flat.mean, flat.low, flat.high, flat.p_value), (0.0, 0.0, 0.0, 1.0))
        up = paired_interval([0.5] * 4)
        self.assertEqual((up.low, up.p_value), (0.5, 0.0))
        self.assertEqual(paired_interval([]).n, 0)

    def test_welch(self):
        a, b = [5.0, 6.0, 7.0, 8.0], [1.0, 2.0, 3.0]
        interval = welch_interval(a, b)
        self.assertAlmostEqual(interval.mean, 4.5)
        self.assertFalse(interval.paired)
        self.assertGreater(interval.low, 0)
        if HAS_SCIPY:
            from scipy import stats

            result = stats.ttest_ind(a, b, equal_var=False, alternative="greater")
            self.assertAlmostEqual(interval.p_value, result.pvalue, places=8)

    def test_null_coverage_is_near_nominal(self):
        rng = random.Random(3)
        misses = sum(paired_interval([rng.gauss(0, 1) for _ in range(10)]).low > 0 for _ in range(4000))
        self.assertLess(abs(misses / 4000 - 0.025), 0.01)


class TestHolm(unittest.TestCase):
    def test_step_down(self):
        self.assertEqual(holm([0.01, 0.04, 0.03, 0.005], 0.05), [True, False, False, True])
        self.assertEqual(holm([0.001, 0.012, 0.03], 0.05), [True, True, True])
        self.assertEqual(holm([], 0.05), [])

    def test_family_wise_error_under_the_null(self):
        rng = random.Random(5)
        any_rejected = 0
        for _ in range(2000):
            ps = [paired_interval([rng.gauss(0, 1) for _ in range(8)]).p_value for _ in range(20)]
            any_rejected += any(holm(ps, 0.05))
        self.assertLessEqual(any_rejected / 2000, 0.05 + 0.015)


class TestProportion(unittest.TestCase):
    def test_known_values(self):
        # With no successes the upper end is 1 - (tail) ** (1 / n); with all, the lower end is tail ** (1 / n).
        self.assertAlmostEqual(proportion_interval(0, 64).high, 1 - 0.05 ** (1 / 64), places=10)
        self.assertAlmostEqual(proportion_interval(10, 10).low, 0.05 ** (1 / 10), places=10)
        self.assertEqual(proportion_interval(0, 64).low, 0.0)
        self.assertEqual(proportion_interval(10, 10).high, 1.0)
        self.assertEqual((proportion_interval(0, 0).low, proportion_interval(0, 0).high), (0.0, 1.0))
        with self.assertRaises(ValueError):
            proportion_interval(5, 4)
        with self.assertRaises(ValueError):
            beta_ppf(0.0, 1, 1)

    @unittest.skipUnless(HAS_SCIPY, "scipy not installed")
    def test_matches_scipy(self):
        from scipy import stats

        for n in (10, 32, 64, 100):
            for k in (1, 3, n // 2, n - 1):
                interval = proportion_interval(k, n, 0.9)
                self.assertAlmostEqual(interval.low, stats.beta.ppf(0.05, k, n - k + 1), places=9)
                self.assertAlmostEqual(interval.high, stats.beta.ppf(0.95, k + 1, n - k), places=9)

    def test_tolerance_and_resolution(self):
        self.assertAlmostEqual(resolvable_share(64), 0.0457, places=4)
        self.assertEqual(resolvable_share(0), 1.0)
        # 64 trials: a 10% tolerance holds with at most 2 shortfalls, 5% only with none, 4% never.
        self.assertEqual(max_passing_count(64, 0.10), 2)
        self.assertEqual(max_passing_count(64, 0.05), 0)
        self.assertEqual(max_passing_count(64, 0.04), -1)
        self.assertTrue(within_tolerance(2, 64, 0.10))
        self.assertFalse(within_tolerance(3, 64, 0.10))
        self.assertFalse(within_tolerance(0, 0, 0.5))

    def test_coverage_of_the_upper_end(self):
        # The upper end is a one-sided 95% bound: a true share is above it at most 5% of the time.
        rng = random.Random(11)
        for p in (0.03, 0.1, 0.3):
            misses = sum(
                proportion_interval(sum(rng.random() < p for _ in range(64)), 64).high < p for _ in range(3000)
            )
            with self.subTest(p=p):
                self.assertLessEqual(misses / 3000, 0.05 + 0.01)


if __name__ == "__main__":
    unittest.main()
