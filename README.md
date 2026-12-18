# EvalStats

Experiment design and power analysis for frozen LLM eval suites.

EvalStats answers one question for an eval suite you already have:
**what quality delta can this suite actually detect, at what error
rates, and how many cases would a given claim require?**

It is a limits-and-sizing tool, not a proof machine. Its most useful
output is often "this suite cannot decide that" - said with numbers,
before a ship call gets made on a delta the suite never had the power
to see.

Built over two of my frozen corpora (Checkpoint Eval, SwapProof) and
the 500-question scale of a production eval suite I run at work, whose
per-case data is not in this repo and was never reconstructed (see
Limitations).

## Headline results

Two-sided alpha 0.05, target power 80%, planning baseline 89% pass
rate. Paired figures are exact (enumeration for the exact McNemar
test); unpaired figures use the standard two-proportion normal
approximation and are approximations. "Not reachable" means even the
most favourable split at that discordance rate cannot reach 80% power.

| Suite | n | Unpaired MDE | Paired MDE at q = 5% | q = 10% | q = 15% | q measured |
|---|---|---|---|---|---|---|
| Checkpoint Eval | 48 | 17.9 pp | not reachable | not reachable | not reachable | - |
| SwapProof | 240 | 8.0 pp | 4.1 pp | 5.9 pp | 7.2 pp | 7.6 pp at q = 16.7% |
| Production-scale suite | 500 | 5.5 pp | 2.9 pp | 4.1 pp | 5.0 pp | scenario only |

The 48-case suite, worked as the limits example: even in the idealised
case where every changed case changes in the improving direction
(q = delta), its MDE is 16.0 pp, and its power is 35% for a 10 pp
delta, 75% for 15 pp, 94% for 20 pp. At any realistic discordance rate
it cannot certify any improvement at 80% power. It is a regression
tripwire. EvalStats exists so that sentence comes from a computation,
not a vibe.

### What n does a claim require?

Paired n is total cases (same cases, both systems). Unpaired n is per
arm, so double it for total cases. A paired delta can never exceed the
discordance rate carrying it, so a 10 pp delta at q = 5% is infeasible,
not merely expensive.

| Delta | Paired q = 5% | q = 10% | q = 15% | Unpaired per arm |
|---|---|---|---|---|
| 2 pp | 1035 | 2043 | 3028 | 3843 |
| 3 pp | 463 | 920 | 1362 | 1708 |
| 5 pp | 157 | 337 | 498 | 615 |
| 10 pp | infeasible | 78 | 122 | 154 |

## Measured pairs, tested properly

Power analysis needs a discordance rate, and guessing one is how
suites get oversold. Where a frozen corpus holds genuine per-case
paired outcomes, EvalStats measures q and runs the tests on the real
pairs (data/, with provenance hashes in data/PROVENANCE.json).

**SwapProof model swap** (open_tuned to open_b_tuned, same 240 frozen
questions): pass rates 88.3% to 91.7%, headline delta +3.3 pp, with
24 improvements and 16 regressions, so q is measured at 16.7%.
Exact McNemar p = 0.268; bootstrap 95% CI for the delta is
[-1.7, +8.3] pp. The decision rule below returns
**insufficient-evidence**: at the measured discordance the suite has
only 42% power for a 5 pp minimum important delta. The +3.3 pp
headline is not distinguishable from noise at n = 240.

**Checkpoint Eval calibration** (deterministic detector flags vs
frozen human ratings, 36 scenarios): agreement 94.4%, Cohen's kappa
0.869, discordance 5.6%, McNemar p = 1.0. No evidence the detector
flags at a different rate than the human ratings, on a sample too
small to say much more - which is also reported, not hidden.

## The decision rule

`evalstats.decide(a, b, mid)` takes paired per-case outcomes and a
minimum important delta chosen before looking at the results, and
returns ship, hold, or insufficient-evidence:

- **ship**: exact McNemar p <= alpha and the bootstrap CI for the
  delta excludes zero from above.
- **hold**: p <= alpha and the CI excludes zero from below.
- **insufficient-evidence**: everything else, with a reason
  (underpowered-for-mid, or no-significant-difference).

Validated on 400 synthetic suites per scenario with known ground
truth (n = 240, q = 12%, MID 5 pp): it ships 73% of true +6 pp
suites, holds 73% of true -6 pp suites, and at a true delta of zero
it ships 0.75% and holds 1.0% of the time, answering
insufficient-evidence for the rest. Zero cross-errors. Full record in
results/VALIDATION.md.

## An illustrative comparison, labelled as one

The published aggregate for the 500-question production suite is a
move from 72% to 89% correct-and-source-supported answers: a 17 pp
observed delta. A 500-case suite's forward-looking unpaired MDE is
5.5 pp, so the observed move is about 3.1x that floor. This is a
planning comparison only. Retrospective power does not establish that
the improvement was statistically significant; the per-case paired
outcomes needed for that test are not available and were not
reconstructed.

## Method

- **Paired power** enumerates the exact McNemar test: discordant
  count m ~ Binomial(n, q), split b ~ Binomial(m, p10 / q), rejection
  when the two-sided exact p-value clears alpha. No normal
  approximation anywhere in the paired path.
- **q, the discordance rate, drives paired power.** It is measured
  from a real paired corpus where one exists and reported as a
  scenario range (5%, 10%, 15%) where it does not. A scenario figure
  is never presented as a measured one.
- **Unpaired figures** use the standard two-proportion planning
  formula with the variance evaluated at the baseline, labelled an
  approximation wherever it appears.
- **Validation**: the exact enumeration is cross-checked against an
  independent Monte Carlo code path (agreement within 0.002 on the
  recorded grid); synthetic suites with known deltas are detected at
  the predicted rates; 15 pytest tests cover known values, null size,
  monotonicity, and the committed data's integrity against the source
  repos' published aggregates.

## Data and provenance

`data/swapproof_swap_pairs.csv` and
`data/checkpoint_calibration_pairs.csv` hold derived per-case binary
outcomes only (no question or answer text), extracted by
`tools/extract_pairs.py` from the frozen files of
[checkpoint-eval-agent](https://github.com/Mandy8639/checkpoint-eval-agent)
and [swapproof](https://github.com/Mandy8639/swapproof), with source
file hashes in `data/PROVENANCE.json`. The extractor cross-checks its
per-question pass definitions against SwapProof's published scorecard
(correctness and verdict accuracy for both systems, exact match)
before writing anything.

## Limitations

- Hash-locking a frozen suite proves the data did not change. It does
  not prove the suite was never contaminated or tuned against.
- Retrospective power does not establish significance. Only a test on
  the paired outcomes does, and where those outcomes do not exist,
  EvalStats does not invent them.
- The SwapProof systems are deterministic rule-based simulators over
  a frozen synthetic benchmark (the source repo's own honesty note).
  The statistics are exact; the domain realism is the benchmark's,
  not a live model's.
- Paired MDE at a fixed q assumes the split can move freely inside
  that discordance. Real changes can raise q as they move the delta,
  which makes real detection harder, not easier, than the table.
- The unpaired numbers are normal approximations. At small n or
  extreme baselines they drift; the paired exact path is the one to
  trust where pairing exists.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest            # 15 tests
.venv/bin/python scripts/run_analysis.py   # writes results/results.json
.venv/bin/python scripts/build_page.py     # writes docs/index.html
```

Demo: the static results page in `docs/` is served via GitHub Pages
and is generated from `results/results.json`; it shows the same
numbers as this README because both come from the same file.
