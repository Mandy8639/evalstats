"""Power analysis for eval-suite comparisons.

Two designs are covered:

- Paired (same cases run under system A and system B): the exact McNemar
  test on discordant cases. Power is computed by exact enumeration of the
  discordant-count distribution, not by a normal approximation. The inputs
  that drive paired power are the improvement rate p10 (A fails, B passes),
  the regression rate p01 (A passes, B fails), their sum q (the discordance
  rate) and their difference delta = p10 - p01.
- Unpaired (two independent case sets): the standard two-proportion
  normal-approximation formulas, clearly labelled as approximations.

Every function here is a computation from stated inputs. Nothing in this
module contains an empirical claim.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import binom, norm

ALPHA = 0.05
POWER = 0.80


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for discordant counts b and c.

    b = cases where only B passes (improvements), c = cases where only A
    passes (regressions). Under the null, each discordant case is a fair
    coin flip between the two directions.
    """
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    return float(min(1.0, 2.0 * binom.cdf(k, m, 0.5)))


def paired_power_exact(n: int, p10: float, p01: float, alpha: float = ALPHA) -> float:
    """Exact power of the two-sided exact McNemar test.

    Enumerates the number of discordant cases m ~ Binomial(n, q) and, given
    m, the split b ~ Binomial(m, p10 / q). Concordant cases carry no
    information for McNemar and drop out by construction.
    """
    q = p10 + p01
    if q <= 0:
        return 0.0
    if not (0 <= p01 and 0 <= p10 and q <= 1):
        raise ValueError("need 0 <= p01, p10 and p10 + p01 <= 1")
    pi = p10 / q
    total = 0.0
    for m in range(0, n + 1):
        pm = binom.pmf(m, n, q)
        if pm < 1e-15:
            continue
        b_vals = np.arange(0, m + 1)
        split_probs = binom.pmf(b_vals, m, pi)
        k_vals = np.minimum(b_vals, m - b_vals)
        p_vals = np.minimum(1.0, 2.0 * binom.cdf(k_vals, m, 0.5))
        total += pm * float(np.sum(split_probs[p_vals <= alpha]))
    return float(total)


def paired_power_mc(
    n: int,
    p10: float,
    p01: float,
    alpha: float = ALPHA,
    reps: int = 20000,
    seed: int = 20261217,
) -> float:
    """Monte Carlo power for the same test: an independent code path.

    Simulates discordant counts and splits directly with a seeded RNG and
    applies the exact McNemar rejection rule case by case. Used only to
    cross-validate paired_power_exact.
    """
    q = p10 + p01
    rng = np.random.default_rng(seed)
    m = rng.binomial(n, q, size=reps)
    pi = p10 / q if q > 0 else 0.5
    b = rng.binomial(np.maximum(m, 0), pi)
    c = m - b
    k = np.minimum(b, c)
    with np.errstate(invalid="ignore"):
        p_vals = np.minimum(1.0, 2.0 * binom.cdf(k, np.maximum(m, 1), 0.5))
    p_vals = np.where(m == 0, 1.0, p_vals)
    return float(np.mean(p_vals <= alpha))


def _split(q: float, delta: float) -> tuple[float, float]:
    """(p10, p01) for a discordance rate q and a net delta."""
    return (q + delta) / 2.0, (q - delta) / 2.0


def paired_mde(
    n: int,
    q: float,
    alpha: float = ALPHA,
    power_target: float = POWER,
) -> float | None:
    """Smallest delta detectable at the target power for a paired design.

    Holds the discordance rate q fixed and moves the split. delta cannot
    exceed q (every discordant case moving one way). Returns None when
    even delta = q cannot reach the target power at this n and q: the
    suite cannot certify any improvement of that shape, which is itself
    the finding.
    """
    p10, p01 = _split(q, q)  # delta = q, the most favourable split at this q
    if paired_power_exact(n, p10, p01, alpha) < power_target:
        return None
    lo, hi = 0.0, q
    for _ in range(60):
        mid = (lo + hi) / 2.0
        p10, p01 = _split(q, mid)
        if paired_power_exact(n, p10, p01, alpha) >= power_target:
            hi = mid
        else:
            lo = mid
    return float(hi)


def paired_mde_idealised(
    n: int,
    alpha: float = ALPHA,
    power_target: float = POWER,
) -> float:
    """MDE in the idealised case q = delta (zero regressions).

    The most favourable pairing physically possible for a given delta:
    every changed case changes in the improving direction. Real suites do
    worse; this is a floor, not a forecast.
    """
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if paired_power_exact(n, mid, 0.0, alpha) >= power_target:
            hi = mid
        else:
            lo = mid
    return float(hi)


def required_n_paired(
    delta: float,
    q: float,
    alpha: float = ALPHA,
    power_target: float = POWER,
    n_cap: int = 50000,
) -> int | None:
    """Smallest n whose exact paired power reaches the target, or None."""
    if delta > q:
        raise ValueError("delta cannot exceed q for a paired design")
    p10, p01 = _split(q, delta)
    lo = 1
    if paired_power_exact(lo, p10, p01, alpha) >= power_target:
        return lo
    hi = 2
    while hi <= n_cap and paired_power_exact(hi, p10, p01, alpha) < power_target:
        lo, hi = hi, hi * 2
    if hi > n_cap:
        return None
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if paired_power_exact(mid, p10, p01, alpha) >= power_target:
            hi = mid
        else:
            lo = mid
    return int(hi)


def unpaired_mde(
    n_per_arm: int,
    baseline: float,
    alpha: float = ALPHA,
    power_target: float = POWER,
) -> float:
    """Normal-approximation MDE for two independent arms of n cases each.

    delta = (z_{1-alpha/2} + z_{power}) * sqrt(2 * p * (1-p) / n), with
    the variance evaluated at the baseline for both arms: the standard
    sample-size planning convention. It is direction-symmetric by
    construction, which makes it mildly conservative for improvements
    toward a 100% ceiling and mildly optimistic for regressions toward
    50%. Labelled an approximation wherever reported.
    """
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power_target)
    return float(z * np.sqrt(2 * baseline * (1 - baseline) / n_per_arm))


def required_n_unpaired(
    delta: float,
    baseline: float,
    alpha: float = ALPHA,
    power_target: float = POWER,
) -> int:
    """Normal-approximation cases per arm (total cases = 2x this).

    Same baseline-variance planning convention as unpaired_mde.
    """
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power_target)
    var = 2 * baseline * (1 - baseline)
    return int(np.ceil(z * z * var / (delta * delta)))
