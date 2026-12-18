"""Statistics on real paired per-case outcomes."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .power import mcnemar_exact_p


def load_pairs_csv(path: str | Path, col_a: str, col_b: str) -> tuple[np.ndarray, np.ndarray]:
    """Load two binary outcome columns as aligned 0/1 arrays."""
    a, b = [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            a.append(int(row[col_a]))
            b.append(int(row[col_b]))
    return np.array(a, dtype=float), np.array(b, dtype=float)


def bootstrap_diff_ci(
    a: np.ndarray,
    b: np.ndarray,
    reps: int = 10000,
    seed: int = 20261217,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap CI for mean(b) - mean(a), resampling cases.

    Cases are resampled as pairs, preserving the pairing. Seeded, so the
    interval is reproducible from the committed data.
    """
    n = len(a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(reps, n))
    diffs = b[idx].mean(axis=1) - a[idx].mean(axis=1)
    lo_q = (1 - level) / 2 * 100
    hi_q = (1 + level) / 2 * 100
    lo, hi = np.percentile(diffs, [lo_q, hi_q])
    return float(lo), float(hi)


def cohens_kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's kappa between two binary raters."""
    n = len(a)
    po = float(np.mean(a == b))
    pa = float(np.mean(a))
    pb = float(np.mean(b))
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe >= 1.0:
        return 1.0
    return (po - pe) / (1 - pe)


def paired_summary(a: np.ndarray, b: np.ndarray) -> dict:
    """Full paired summary: rates, discordants, McNemar, bootstrap CI."""
    n = len(a)
    improvements = int(np.sum((a == 0) & (b == 1)))  # A fails, B passes
    regressions = int(np.sum((a == 1) & (b == 0)))  # A passes, B fails
    lo, hi = bootstrap_diff_ci(a, b)
    return {
        "n": n,
        "pass_rate_a": float(np.mean(a)),
        "pass_rate_b": float(np.mean(b)),
        "delta": float(np.mean(b) - np.mean(a)),
        "improvements_b_only": improvements,
        "regressions_a_only": regressions,
        "discordance_rate": (improvements + regressions) / n,
        "mcnemar_exact_p": mcnemar_exact_p(improvements, regressions),
        "bootstrap_ci_95": [lo, hi],
    }
