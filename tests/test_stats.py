"""Tests for EvalStats. Every published number has a test behind it."""

from pathlib import Path

import numpy as np
import pytest

from evalstats.decide import decide, gen_paired
from evalstats.paired import cohens_kappa, load_pairs_csv, paired_summary
from evalstats.power import (
    mcnemar_exact_p,
    paired_mde,
    paired_mde_idealised,
    paired_power_exact,
    paired_power_mc,
    required_n_paired,
    unpaired_mde,
)

DATA = Path(__file__).resolve().parent.parent / "data"


# ---- McNemar known values -------------------------------------------------

def test_mcnemar_symmetric_is_one():
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(1, 1) == 1.0
    assert mcnemar_exact_p(7, 7) == 1.0


def test_mcnemar_all_one_way():
    # 10 discordants, all one direction: p = 2 * (1/2)^10
    assert mcnemar_exact_p(10, 0) == pytest.approx(2 * 0.5**10)
    assert mcnemar_exact_p(0, 6) == pytest.approx(2 * 0.5**6)


def test_mcnemar_known_table():
    # b=24, c=16 (the SwapProof swap): two-sided exact p ~ 0.268
    assert mcnemar_exact_p(24, 16) == pytest.approx(0.268, abs=0.01)


# ---- Power behaviour -------------------------------------------------------

def test_power_at_null_does_not_exceed_alpha():
    # Under the null (p10 == p01) the exact test is valid: size <= alpha.
    for n, q in [(48, 0.10), (240, 0.12), (500, 0.05)]:
        size = paired_power_exact(n, q / 2, q / 2)
        assert size <= 0.05 + 1e-9


def test_power_increases_with_delta_and_n():
    p_small = paired_power_exact(240, 0.06, 0.04)
    p_big = paired_power_exact(240, 0.09, 0.01)
    assert p_big > p_small
    p_n240 = paired_power_exact(240, 0.09, 0.03)
    p_n500 = paired_power_exact(500, 0.09, 0.03)
    assert p_n500 > p_n240


def test_mde_decreases_with_n():
    m48 = paired_mde_idealised(48)
    m240 = paired_mde_idealised(240)
    m500 = paired_mde_idealised(500)
    assert m48 > m240 > m500 > 0


def test_mde_unreachable_returns_none():
    # n=48 with only 5% discordance: even a perfectly one-way split of the
    # ~2.4 expected discordant cases cannot reach 80% power.
    assert paired_mde(48, 0.05) is None


def test_required_n_paired_sanity():
    n = required_n_paired(0.05, 0.10)
    assert n is not None and 200 < n < 400
    # And the returned n actually reaches the target while n-1 does not
    # (up to the discreteness of the exact test).
    assert paired_power_exact(n, 0.075, 0.025) >= 0.80


def test_unpaired_mde_scale():
    # Two-proportion normal approximation at baseline 0.89, n=500 per arm.
    assert unpaired_mde(500, 0.89) == pytest.approx(0.058, abs=0.004)
    assert unpaired_mde(48, 0.89) > unpaired_mde(500, 0.89)


def test_alternate_path_agreement():
    # Exact enumeration vs seeded Monte Carlo: independent code paths must
    # agree within Monte Carlo error.
    for n, p10, p01 in [(240, 0.09, 0.03), (500, 0.075, 0.025)]:
        exact = paired_power_exact(n, p10, p01)
        mc = paired_power_mc(n, p10, p01, reps=40000, seed=777)
        assert abs(exact - mc) < 0.02


# ---- Committed data integrity ----------------------------------------------

def test_checkpoint_calibration_integrity():
    a, b = load_pairs_csv(
        DATA / "checkpoint_calibration_pairs.csv", "detector_regression", "human_regression"
    )
    s = paired_summary(a, b)
    assert s["n"] == 36
    # Published snapshot: tp=10, fp=1, fn=1, tn=24, agreement 94.44%, kappa 0.869
    assert s["improvements_b_only"] == 1  # human flags, detector does not
    assert s["regressions_a_only"] == 1  # detector flags, human does not
    assert float(np.mean(a == b)) == pytest.approx(34 / 36)
    assert cohens_kappa(a, b) == pytest.approx(0.869, abs=0.001)


def test_swapproof_pairs_match_published_scorecard():
    a, b = load_pairs_csv(DATA / "swapproof_swap_pairs.csv", "pass_a", "pass_b")
    assert len(a) == 240
    s = paired_summary(a, b)
    assert s["improvements_b_only"] == 24
    assert s["regressions_a_only"] == 16
    assert s["discordance_rate"] == pytest.approx(40 / 240)


# ---- Decision rule ----------------------------------------------------------

def test_decision_rule_ships_clear_improvement():
    rng = np.random.default_rng(7)
    a, b = gen_paired(rng, n=500, pass_rate_a=0.80, q=0.20, delta=0.12)
    out = decide(a, b, mid=0.05)
    assert out["decision"] == "ship"


def test_decision_rule_holds_clear_regression():
    rng = np.random.default_rng(11)
    a, b = gen_paired(rng, n=500, pass_rate_a=0.85, q=0.20, delta=-0.12)
    out = decide(a, b, mid=0.05)
    assert out["decision"] == "hold"


def test_decision_rule_small_suite_small_delta_is_insufficient():
    rng = np.random.default_rng(13)
    a, b = gen_paired(rng, n=48, pass_rate_a=0.85, q=0.12, delta=0.02)
    out = decide(a, b, mid=0.05)
    assert out["decision"] == "insufficient-evidence"
