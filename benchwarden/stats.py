"""Paired statistics for interleaved benchmark rounds. Standard library only.

Every comparison works on per round log ratios r = log(t_arm / t_baseline) of rounds where both arms ran, so slow drift
of the GPU (clocks, temperature, neighbours) cancels within a round.
"""
import math
import random
from statistics import median

MIN_ROUNDS = 8
LEVEL = 0.95


def quantile(values, q):
    """Linear interpolation quantile of a non empty list."""
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = q * (len(xs) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def summary(values):
    """Median, p10, p90 and a robust spread (1.4826 MAD over the median) of positive timings."""
    xs = [v for v in values if v is not None and math.isfinite(v)]
    if not xs:
        return None
    mid = median(xs)
    mad = median(abs(x - mid) for x in xs)
    return {"n": len(xs), "median": mid, "p10": quantile(xs, 0.1), "p90": quantile(xs, 0.9),
            "rcv": (1.4826 * mad / mid) if mid else None}


def paired_log_ratios(arm, base):
    """log(arm / base) for the rounds where both have a positive value."""
    out = []
    for a, b in zip(arm, base):
        if a is not None and b is not None and a > 0 and b > 0:
            out.append(math.log(a / b))
    return out


def sign_test_ci(values, level=LEVEL):
    """Distribution free interval for the median: order statistics from the binomial(n, 1/2) tail."""
    xs = sorted(values)
    n = len(xs)
    alpha = 1 - level
    k = 0  # number of order statistics cut from each end
    tail = 0.0
    for j in range(n // 2 + 1):
        tail += math.comb(n, j) / 2 ** n
        if 2 * tail > alpha:
            break
        k = j + 1
    if k == 0:
        return xs[0], xs[-1]
    return xs[k - 1], xs[n - k]


def bootstrap_ci(values, level=LEVEL, resamples=2000, seed=0):
    """Percentile bootstrap interval of the median, with a fixed seed so a report is reproducible."""
    rng = random.Random(seed)
    n = len(values)
    meds = sorted(median(rng.choices(values, k=n)) for _ in range(resamples))
    alpha = 1 - level
    return quantile(meds, alpha / 2), quantile(meds, 1 - alpha / 2)


def interval(values, level=LEVEL, seed=0):
    """The wider of the sign test and bootstrap intervals, so the verdict errs toward "within noise"."""
    s_lo, s_hi = sign_test_ci(values, level)
    b_lo, b_hi = bootstrap_ci(values, level, seed=seed)
    return min(s_lo, b_lo), max(s_hi, b_hi)


def noise_band(aa_ratios=None, floor=0.0):
    """Half width, in log ratio, of what counts as no change: the gap the A/A arm shows between two processes of the
    same code in this container (its median), or the published floor for the GPU type, whichever is larger. Sampling
    noise is already in each comparison's own interval."""
    band = math.log1p(floor) if floor else 0.0
    if aa_ratios and len(aa_ratios) >= MIN_ROUNDS:
        band = max(band, abs(median(aa_ratios)))
    return band


def verdict(lo, hi, band):
    """'faster' and 'slower' are about the arm against the baseline, in time per call."""
    if hi < -band:
        return "faster"
    if lo > band:
        return "slower"
    return "within noise"


def compare(arm, base, band, level=LEVEL, seed=0):
    """Paired comparison of two lists of round values. Speedup is baseline time over arm time."""
    ratios = paired_log_ratios(arm, base)
    if len(ratios) < MIN_ROUNDS:
        return {"pairs": len(ratios), "verdict": f"too few rounds (need {MIN_ROUNDS})"}
    mid = median(ratios)
    lo, hi = interval(ratios, level, seed)
    return {"pairs": len(ratios), "speedup": math.exp(-mid), "speedup_lo": math.exp(-hi), "speedup_hi": math.exp(-lo),
            "band_pct": 100 * math.expm1(band), "verdict": verdict(lo, hi, band)}


def geomean(values):
    xs = [v for v in values if v is not None and v > 0 and math.isfinite(v)]
    return math.exp(sum(math.log(v) for v in xs) / len(xs)) if xs else None
