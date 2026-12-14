import math
import random

from benchwarden import stats


def test_sign_test_interval_uses_binomial_order_statistics():
    assert stats.sign_test_ci(list(range(1, 11))) == (2, 9)
    lo, hi = stats.sign_test_ci(list(range(1, 31)))
    assert (lo, hi) == (10, 21)


def test_sign_test_interval_covers_the_median_about_95_percent():
    rng = random.Random(1)
    hits = 0
    for _ in range(400):
        xs = [rng.gauss(0, 1) for _ in range(20)]
        lo, hi = stats.sign_test_ci(xs)
        hits += lo <= 0 <= hi
    assert 0.92 <= hits / 400 <= 1.0


def test_bootstrap_is_reproducible():
    xs = [math.log(1 + 0.01 * i) for i in range(12)]
    assert stats.bootstrap_ci(xs, seed=3) == stats.bootstrap_ci(xs, seed=3)


def test_clear_speedup_is_faster_and_noise_is_not():
    rng = random.Random(0)
    base = [10 * (1 + rng.gauss(0, 0.01)) for _ in range(20)]
    head = [b * 0.8 * (1 + rng.gauss(0, 0.01)) for b in base]
    same = [b * (1 + rng.gauss(0, 0.01)) for b in base]
    fast = stats.compare(head, base, band=math.log1p(0.02))
    assert fast["verdict"] == "faster" and 1.2 < fast["speedup"] < 1.3
    assert stats.compare(same, base, band=math.log1p(0.02))["verdict"] == "within noise"
    slow = stats.compare(base, head, band=0.0)
    assert slow["verdict"] == "slower"


def test_a_gain_inside_the_aa_gap_counts_as_no_change():
    rng = random.Random(2)
    base = [10 * (1 + rng.gauss(0, 0.01)) for _ in range(16)]
    aa = [b * 1.04 * (1 + rng.gauss(0, 0.01)) for b in base]
    head = [b * 0.97 * (1 + rng.gauss(0, 0.01)) for b in base]
    band = stats.noise_band(stats.paired_log_ratios(aa, base))
    assert math.log1p(0.03) < band < math.log1p(0.05)
    assert stats.compare(head, base, band)["verdict"] == "within noise"
    assert stats.compare(head, base, 0.0)["verdict"] == "faster"


def test_too_few_rounds_gives_no_verdict():
    assert "too few" in stats.compare([1.0] * 5, [1.0] * 5, 0.0)["verdict"]


def test_missing_rounds_are_skipped_in_pairs():
    assert stats.paired_log_ratios([1.0, None, 2.0], [1.0, 1.0, None]) == [0.0]


def test_floor_sets_the_band_without_aa():
    assert math.isclose(stats.noise_band(None, 0.03), math.log1p(0.03))


def test_summary_and_geomean():
    s = stats.summary([1.0, 2.0, 3.0, None])
    assert s["n"] == 3 and s["median"] == 2.0
    assert math.isclose(stats.geomean([2.0, 8.0]), 4.0)
    assert stats.geomean([]) is None
