# Validation record

Generated alongside results/results.json by scripts/run_analysis.py and
the pytest suite. All randomness is seeded; re-running reproduces these
numbers.

## Unit and integrity tests

15 pytest tests, all passing (python -m pytest). They cover: McNemar
known values (symmetric tables give p = 1; 10-0 discordants give
p = 2 x 0.5^10; the real swap table 24/16 gives p ~ 0.268); exact-test
size at the null never exceeding alpha; power increasing in delta and n;
MDE decreasing in n; unreachable MDE returning null at n=48, q=0.05;
required-n round-trip (the returned n reaches 80% power); committed
data integrity (Checkpoint calibration CSV reproduces the published
tp=10, fp=1, fn=1, tn=24, agreement 34/36, kappa 0.869; SwapProof pairs
CSV reproduces the published scorecard correctness and verdict accuracy
for both swap systems via the extractor cross-check).

## Alternate code path (power)

Exact enumeration vs seeded Monte Carlo (40,000 reps), independent
implementations of the same test:

| n | p10 | p01 | exact | Monte Carlo | abs diff |
|---|---|---|---|---|---|
| 240 | 0.09 | 0.03 | 0.7243 | 0.7262 | 0.0019 |
| 48 | 0.15 | 0.00 | 0.7456 | 0.7473 | 0.0017 |
| 500 | 0.075 | 0.025 | 0.9413 | 0.9403 | 0.0010 |

## Synthetic detection (known true delta)

Simulated paired suites with a known delta; the exact McNemar test's
empirical rejection rate over 1,000 reps vs the predicted power:

| config | predicted power | empirical rejection rate |
|---|---|---|
| n=240, q=0.12, delta +6pp | 0.7243 | 0.702 |
| n=500, q=0.10, delta +5pp | 0.9413 | 0.950 |

Both empirical rates sit within Monte Carlo error of the predictions.

## Decision rule on known-delta suites

400 synthetic suites per scenario (n=240, baseline 0.85, q=0.12,
MID 5pp):

| true delta | ship | hold | insufficient-evidence |
|---|---|---|---|
| +6pp | 0.7325 | 0.0000 | 0.2675 |
| 0 | 0.0075 | 0.0100 | 0.9825 |
| -6pp | 0.0000 | 0.7325 | 0.2675 |

False ship and false hold at the null are 0.75% and 1.0%, well under
the 5% alpha (the exact test plus the CI gate is conservative). There
are zero cross-errors: no ships when the truth is a regression, no
holds when the truth is an improvement. The rule ships, so it is part
of the library (src/evalstats/decide.py), not just a design note.
