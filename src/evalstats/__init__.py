"""EvalStats: experiment design and power analysis for frozen eval suites."""

from .power import (
    mcnemar_exact_p,
    paired_mde,
    paired_mde_idealised,
    paired_power_exact,
    paired_power_mc,
    required_n_paired,
    required_n_unpaired,
    unpaired_mde,
)
from .paired import bootstrap_diff_ci, cohens_kappa, load_pairs_csv, paired_summary
from .decide import decide, validate_decision_rule

__all__ = [
    "mcnemar_exact_p",
    "paired_mde",
    "paired_mde_idealised",
    "paired_power_exact",
    "paired_power_mc",
    "required_n_paired",
    "required_n_unpaired",
    "unpaired_mde",
    "bootstrap_diff_ci",
    "cohens_kappa",
    "load_pairs_csv",
    "paired_summary",
    "decide",
    "validate_decision_rule",
]
