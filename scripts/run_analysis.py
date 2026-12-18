"""Run the full EvalStats analysis and write results/results.json.

Every number published in the README and on the demo page comes out of
this script, computed from the committed data files (data/) by the
library in src/evalstats. Re-running it reproduces the same numbers
(all randomness is seeded).

Run:  python scripts/run_analysis.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evalstats.decide import gen_paired, validate_decision_rule  # noqa: E402
from evalstats.paired import (  # noqa: E402
    cohens_kappa,
    load_pairs_csv,
    paired_summary,
)
from evalstats.power import (  # noqa: E402
    ALPHA,
    POWER,
    mcnemar_exact_p,
    paired_mde,
    paired_mde_idealised,
    paired_power_exact,
    paired_power_mc,
    required_n_paired,
    required_n_unpaired,
    unpaired_mde,
)

BASELINE = 0.89  # planning baseline: the published end state of the 500-question suite
Q_SCENARIOS = [0.05, 0.10, 0.15]


def pp(x: float | None) -> float | None:
    return None if x is None else round(x * 100, 2)


def suite_block(n: int, extra_q: float | None = None) -> dict:
    paired = {}
    for q in Q_SCENARIOS:
        paired[f"q={q:.2f}"] = pp(paired_mde(n, q))
    if extra_q is not None:
        paired[f"q={extra_q:.4f} (measured)"] = pp(paired_mde(n, extra_q))
    return {
        "n": n,
        "unpaired_mde_pp": pp(unpaired_mde(n, BASELINE)),
        "unpaired_note": "per-arm n equals the suite size; an unpaired design needs 2n cases total",
        "paired_mde_pp_by_q": paired,
        "ci_half_width_pp_at_baseline": round(
            1.96 * np.sqrt(BASELINE * (1 - BASELINE) / n) * 100, 2
        ),
    }


def main() -> None:
    results: dict = {
        "meta": {
            "alpha": ALPHA,
            "power_target": POWER,
            "planning_baseline": BASELINE,
            "note": (
                "All values computed by scripts/run_analysis.py from data/ "
                "with src/evalstats. Paired power is exact enumeration for "
                "the exact McNemar test. Unpaired figures use the standard "
                "two-proportion normal approximation and are labelled as "
                "approximations. Paired MDE holds the discordance rate q "
                "fixed; null entries mean even the most favourable split "
                "at that q cannot reach 80% power at that n."
            ),
        }
    }

    # ---- Measured paired corpora ---------------------------------------
    sa, sb = load_pairs_csv(ROOT / "data" / "swapproof_swap_pairs.csv", "pass_a", "pass_b")
    swap = paired_summary(sa, sb)
    swap["systems"] = "SwapProof frozen swap: open_tuned (A) vs open_b_tuned (B), same 240 questions"
    swap["q_measured"] = swap["discordance_rate"]
    results["swapproof_swap"] = swap

    da, db = load_pairs_csv(
        ROOT / "data" / "checkpoint_calibration_pairs.csv",
        "detector_regression",
        "human_regression",
    )
    calib = paired_summary(da, db)
    calib["pairing"] = "Checkpoint Eval calibration: deterministic detector flag (A) vs frozen human rating (B), 36 scenarios"
    calib["agreement_rate"] = float(np.mean(da == db))
    calib["cohens_kappa"] = cohens_kappa(da, db)
    results["checkpoint_calibration"] = calib

    # ---- Per-suite power ------------------------------------------------
    suites = {}
    suites["checkpoint_eval_48"] = suite_block(48)
    # Worked limits example: the 48-case suite in the idealised case.
    suites["checkpoint_eval_48"]["idealised_mde_pp"] = pp(paired_mde_idealised(48))
    suites["checkpoint_eval_48"]["idealised_power_at_delta"] = {
        f"delta={d:.2f}": round(paired_power_exact(48, d, 0.0), 4)
        for d in (0.10, 0.15, 0.20)
    }
    suites["checkpoint_eval_48"]["measured_q_anchor"] = {
        "q": calib["discordance_rate"],
        "source": "checkpoint calibration corpus (detector vs human pairing, n=36)",
        "paired_mde_pp_at_this_q_for_n48": pp(paired_mde(48, calib["discordance_rate"])),
    }
    suites["swapproof_240"] = suite_block(240, extra_q=swap["q_measured"])
    suites["verizon_scale_500"] = suite_block(500)
    suites["verizon_scale_500"]["paired_data_status"] = (
        "No per-case data exists in this repo for the 500-question suite and "
        "none was reconstructed. Paired figures for n=500 are scenario "
        "ranges only."
    )
    results["suites"] = suites

    # ---- Required sample sizes ------------------------------------------
    req = {"paired": {}, "unpaired_per_arm": {}}
    for delta in (0.02, 0.03, 0.05, 0.10):
        row = {}
        for q in Q_SCENARIOS:
            # delta > q is infeasible for a paired design: a net delta
            # cannot exceed the discordance rate that carries it.
            row[f"q={q:.2f}"] = None if delta > q else required_n_paired(delta, q)
        req["paired"][f"delta={delta:.2f}"] = row
        req["unpaired_per_arm"][f"delta={delta:.2f}"] = required_n_unpaired(delta, BASELINE)
    results["required_n"] = req

    # ---- Illustrative planning comparison (NOT a significance claim) ----
    mde500 = unpaired_mde(500, BASELINE)
    results["verizon_illustrative"] = {
        "observed_delta_pp": 17.0,
        "source": "Published aggregate for the 500-question suite: 72% to 89% correct-and-source-supported answers",
        "unpaired_mde_pp_at_n500": pp(mde500),
        "ratio_observed_to_mde": round(0.17 / mde500, 2),
        "framing": (
            "Illustrative planning comparison only: the observed 17-point "
            "move is about this many times the forward-looking minimum "
            "detectable effect of a 500-case suite. Retrospective power "
            "does not establish that the improvement was statistically "
            "significant; the per-case paired outcomes needed for that "
            "test are not available and were not reconstructed."
        ),
    }

    # ---- Validation 1: alternate code path (exact vs Monte Carlo) -------
    alt = []
    for (n, p10, p01) in [(240, 0.09, 0.03), (48, 0.15, 0.0), (500, 0.075, 0.025)]:
        exact = paired_power_exact(n, p10, p01)
        mc = paired_power_mc(n, p10, p01, reps=40000, seed=777)
        alt.append(
            {
                "n": n,
                "p10": p10,
                "p01": p01,
                "power_exact_enumeration": round(exact, 4),
                "power_monte_carlo": round(mc, 4),
                "abs_diff": round(abs(exact - mc), 4),
            }
        )
    results["validation_alternate_path"] = alt

    # ---- Validation 2: synthetic detection at predicted rate ------------
    rng = np.random.default_rng(4242)
    syn = []
    for (n, q, delta, label) in [
        (240, 0.12, 0.06, "n=240, q=0.12, true delta +6pp"),
        (500, 0.10, 0.05, "n=500, q=0.10, true delta +5pp"),
    ]:
        p10, p01 = (q + delta) / 2, (q - delta) / 2
        predicted = paired_power_exact(n, p10, p01)
        reps = 1000
        hits = 0
        for _ in range(reps):
            a, b = gen_paired(rng, n=n, pass_rate_a=0.85, q=q, delta=delta)
            imp = int(np.sum((a == 0) & (b == 1)))
            reg = int(np.sum((a == 1) & (b == 0)))
            if mcnemar_exact_p(imp, reg) <= ALPHA:
                hits += 1
        syn.append(
            {
                "config": label,
                "predicted_power": round(predicted, 4),
                "empirical_rejection_rate": round(hits / reps, 4),
                "reps": reps,
            }
        )
    results["validation_synthetic_detection"] = syn

    # ---- Validation 3: decision rule on known-delta suites --------------
    results["decision_rule_validation"] = validate_decision_rule(reps=400)

    # ---- Decision rule applied to the real swap pair --------------------
    from evalstats.decide import decide

    results["decision_rule_on_swapproof_swap"] = decide(sa, sb, mid=0.05)

    out = ROOT / "results" / "results.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {out}")
    print(json.dumps(results["swapproof_swap"], indent=2))
    print(json.dumps(results["checkpoint_calibration"], indent=2))


if __name__ == "__main__":
    main()
