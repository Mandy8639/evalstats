"""A three-way ship / hold / insufficient-evidence rule for paired evals.

The rule takes paired per-case outcomes for a baseline system A and a
candidate system B, a minimum important delta (MID) chosen before looking
at the results, and returns one of three decisions:

- ship: the improvement is statistically distinguishable from zero
  (exact McNemar p <= alpha and the bootstrap CI for the delta excludes
  zero from above). The exact test controls the false-ship rate at
  alpha under the null by construction, so significance is the gate.
- hold: the regression is statistically distinguishable from zero
  (p <= alpha and the CI excludes zero from below).
- insufficient-evidence: everything else. The honest output for a small
  suite and a small delta is that the suite cannot decide, and the rule
  says so instead of dressing a coin flip up as a verdict. The output
  carries a reason: "underpowered-for-mid" when the suite could not
  have detected the MID at the target power (so the null result is
  uninformative), or "no-significant-difference" when it could.

Power at the MID is judged at the observed discordance rate, floored
at the MID (if the observed discordance is below the MID, the most
favourable split consistent with the MID is used, and that basis is
reported in the output). An earlier draft of this rule also gated ship
on power-at-MID; that double-counts, because power is a statement about
an effect size, and an observed effect far larger than the MID does
not need power-at-MID to be believed once the exact test rejects.
"""

from __future__ import annotations

import numpy as np

from .paired import bootstrap_diff_ci
from .power import ALPHA, POWER, mcnemar_exact_p, paired_power_exact


def decide(
    a: np.ndarray,
    b: np.ndarray,
    mid: float,
    alpha: float = ALPHA,
    power_target: float = POWER,
    bootstrap_reps: int = 10000,
) -> dict:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)
    improvements = int(np.sum((a == 0) & (b == 1)))
    regressions = int(np.sum((a == 1) & (b == 0)))
    q_hat = (improvements + regressions) / n
    delta_hat = float(np.mean(b) - np.mean(a))
    p_val = mcnemar_exact_p(improvements, regressions)
    ci_lo, ci_hi = bootstrap_diff_ci(a, b, reps=bootstrap_reps)

    q_eff = max(q_hat, mid)
    p10 = (q_eff + mid) / 2.0
    p01 = (q_eff - mid) / 2.0
    power_at_mid = paired_power_exact(n, p10, p01, alpha)
    powered = power_at_mid >= power_target

    if p_val <= alpha and ci_lo > 0:
        decision = "ship"
        reason = "significant-improvement"
    elif p_val <= alpha and ci_hi < 0:
        decision = "hold"
        reason = "significant-regression"
    else:
        decision = "insufficient-evidence"
        reason = "no-significant-difference" if powered else "underpowered-for-mid"

    return {
        "decision": decision,
        "reason": reason,
        "n": n,
        "mid": mid,
        "alpha": alpha,
        "delta_hat": delta_hat,
        "improvements_b_only": improvements,
        "regressions_a_only": regressions,
        "discordance_rate": q_hat,
        "mcnemar_exact_p": p_val,
        "bootstrap_ci_95": [ci_lo, ci_hi],
        "power_at_mid": power_at_mid,
        "power_basis_q": q_eff,
        "powered_for_mid": powered,
    }


def gen_paired(
    rng: np.random.Generator,
    n: int,
    pass_rate_a: float,
    q: float,
    delta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic paired outcomes with a known true delta, by construction.

    p10 = (q + delta)/2 improvements, p01 = (q - delta)/2 regressions,
    P(both pass) = pass_rate_a - p01, the remainder both fail.
    """
    p10 = (q + delta) / 2.0
    p01 = (q - delta) / 2.0
    p11 = pass_rate_a - p01
    p00 = 1.0 - p11 - p10 - p01
    if min(p10, p01, p11, p00) < 0:
        raise ValueError("infeasible (pass_rate_a, q, delta) combination")
    counts = rng.multinomial(n, [p11, p10, p01, p00])
    a = np.concatenate(
        [np.ones(counts[0]), np.zeros(counts[1]), np.ones(counts[2]), np.zeros(counts[3])]
    )
    b = np.concatenate(
        [np.ones(counts[0]), np.ones(counts[1]), np.zeros(counts[2]), np.zeros(counts[3])]
    )
    return a, b


def validate_decision_rule(
    reps: int = 400,
    seed: int = 20261217,
) -> dict:
    """Run the rule on synthetic suites whose true delta is known.

    Scenarios (n = 240, baseline pass rate 0.85, discordance 0.12,
    MID = 0.05): true delta +0.06 (should mostly ship), 0.0 (should
    almost never ship or hold; insufficient-evidence is the honest
    output), -0.06 (should mostly hold). Rates are empirical, from the
    seeded simulation recorded in results/.
    """
    rng = np.random.default_rng(seed)
    scenarios = {
        "true_delta_+0.06": 0.06,
        "true_delta_0.00": 0.0,
        "true_delta_-0.06": -0.06,
    }
    out = {}
    for name, delta in scenarios.items():
        tally = {"ship": 0, "hold": 0, "insufficient-evidence": 0}
        for _ in range(reps):
            a, b = gen_paired(rng, n=240, pass_rate_a=0.85, q=0.12, delta=delta)
            tally[decide(a, b, mid=0.05, bootstrap_reps=2000)["decision"]] += 1
        out[name] = {k: v / reps for k, v in tally.items()}
    return out
