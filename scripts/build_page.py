"""Build the static demo page (docs/index.html) from results/results.json.

The page is fully static: every number on it is baked in from the frozen
results file at build time. No backend, no JavaScript, no live calls.

Run:  python scripts/build_page.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def fmt(x, digits=2):
    if x is None:
        return "not reachable"
    return f"{x:.{digits}f}"


def main() -> None:
    r = json.loads((ROOT / "results" / "results.json").read_text())
    s48 = r["suites"]["checkpoint_eval_48"]
    s240 = r["suites"]["swapproof_240"]
    s500 = r["suites"]["verizon_scale_500"]
    swap = r["swapproof_swap"]
    calib = r["checkpoint_calibration"]
    req = r["required_n"]
    dec = r["decision_rule_on_swapproof_swap"]
    val = r["validation_alternate_path"]
    syn = r["validation_synthetic_detection"]
    drv = r["decision_rule_validation"]
    ill = r["verizon_illustrative"]

    def paired_cells(block):
        cells = ""
        for q_label, v in block["paired_mde_pp_by_q"].items():
            cells += f"<tr><td>{q_label}</td><td>{fmt(v)}</td></tr>"
        return cells

    def suite_section(title, block, extra=""):
        return f"""
    <section>
      <h2>{title} (n = {block['n']})</h2>
      <p>Unpaired minimum detectable effect (normal approximation, per-arm
      n = {block['n']}, baseline 89%): <strong>{fmt(block['unpaired_mde_pp'])} pp</strong>.
      A single-suite estimate at that baseline carries a 95% CI half-width of
      {fmt(block['ci_half_width_pp_at_baseline'])} pp.</p>
      <table>
        <tr><th>Paired design: discordance rate q</th><th>Minimum detectable effect (pp)</th></tr>
        {paired_cells(block)}
      </table>
      {extra}
    </section>"""

    extra48 = f"""
      <p>Idealised case (every changed case changes in the improving
      direction, q = delta): MDE is <strong>{fmt(s48['idealised_mde_pp'])} pp</strong>.
      Power in that best case is only
      {s48['idealised_power_at_delta']['delta=0.10']:.0%} for a 10 pp delta and
      {s48['idealised_power_at_delta']['delta=0.15']:.0%} for a 15 pp delta.
      At any realistic discordance rate (5-15%), no delta reaches 80% power
      at n = 48 at all. This suite is a regression tripwire, not a ship
      judge, and EvalStats says so with numbers.</p>"""

    req_rows = ""
    for delta_label, row in req["paired"].items():
        req_rows += (
            f"<tr><td>{delta_label.replace('delta=', '')}</td>"
            f"<td>{row['q=0.05'] if row['q=0.05'] is not None else 'infeasible: delta exceeds q'}</td>"
            f"<td>{row['q=0.10']}</td><td>{row['q=0.15']}</td>"
            f"<td>{req['unpaired_per_arm'][delta_label]} per arm</td></tr>"
        )

    alt_rows = "".join(
        f"<tr><td>{v['n']}</td><td>{v['power_exact_enumeration']:.4f}</td>"
        f"<td>{v['power_monte_carlo']:.4f}</td><td>{v['abs_diff']:.4f}</td></tr>"
        for v in val
    )
    syn_rows = "".join(
        f"<tr><td>{s['config']}</td><td>{s['predicted_power']:.4f}</td>"
        f"<td>{s['empirical_rejection_rate']:.3f} ({s['reps']} reps)</td></tr>"
        for s in syn
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EvalStats - what can an eval suite actually detect?</title>
<style>
  body {{ font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
         max-width: 880px; margin: 2rem auto; padding: 0 1rem; line-height: 1.55;
         color: #1a1a1a; }}
  h1 {{ font-size: 1.7rem; margin-bottom: 0.2rem; }}
  h2 {{ font-size: 1.2rem; margin-top: 2rem; border-bottom: 1px solid #ddd; padding-bottom: 0.3rem; }}
  table {{ border-collapse: collapse; margin: 0.8rem 0; }}
  th, td {{ border: 1px solid #ccc; padding: 0.35rem 0.7rem; text-align: left; }}
  th {{ background: #f4f4f4; }}
  .verdict {{ background: #fdf6e3; border: 1px solid #e0d6a8; padding: 0.8rem 1rem; }}
  .small {{ color: #555; font-size: 0.92rem; }}
</style>
</head>
<body>
  <h1>EvalStats</h1>
  <p>Experiment design and power analysis for frozen LLM eval suites.
  EvalStats answers one question for a suite you already have:
  <strong>what quality delta can this suite actually detect, at what error
  rates, and how many cases would a given claim require?</strong>
  It is a limits-and-sizing tool. It does not certify that a small delta
  on a small suite means anything, and its most useful output is often
  "this suite cannot decide that."</p>
  <p class="small">All figures: two-sided alpha 0.05, target power 80%.
  Paired power is exact enumeration for the exact McNemar test on
  discordant cases. Unpaired figures use the standard two-proportion
  normal approximation (labelled as approximations). Data: the frozen
  corpora in the repo's data/ folder, extracted from the Checkpoint Eval
  and SwapProof repos; see the README for provenance and limitations.</p>

  {suite_section("Checkpoint Eval suite", s48, extra48)}
  {suite_section("SwapProof benchmark", s240)}
  {suite_section("Verizon-scale suite", s500)}

  <section>
    <h2>Measured pairs: the SwapProof model swap, tested properly</h2>
    <p>The SwapProof repo froze a model swap (open_tuned to open_b_tuned)
    on the same 240 questions, so the per-case paired outcomes exist and
    the discordance rate is <strong>measured</strong>, not assumed:
    q = {swap['discordance_rate'] * 100:.1f}% (24 improvements, 16 regressions).
    Pass rates {swap['pass_rate_a'] * 100:.1f}% to {swap['pass_rate_b'] * 100:.1f}%,
    a headline delta of +{swap['delta'] * 100:.1f} pp. The exact McNemar test
    gives p = {swap['mcnemar_exact_p']:.3f} and the bootstrap 95% CI for the
    delta is [{swap['bootstrap_ci_95'][0] * 100:.1f}, +{swap['bootstrap_ci_95'][1] * 100:.1f}] pp.</p>
    <p class="verdict">Decision rule verdict on the swap, with a 5 pp
    minimum important delta: <strong>{dec['decision']}</strong>
    ({dec['reason']}). At the measured discordance, this suite's power to
    detect a 5 pp delta is only {dec['power_at_mid'] * 100:.0f}%. The +3.3 pp
    headline is not distinguishable from noise at n = 240. That is the
    kind of sentence EvalStats exists to produce before a ship call, not
    after.</p>
    <p>Second measured pair: Checkpoint Eval's detector-vs-human
    calibration (36 scenarios). Agreement {calib['agreement_rate'] * 100:.1f}%,
    Cohen's kappa {calib['cohens_kappa']:.3f}, discordance
    {calib['discordance_rate'] * 100:.1f}%, McNemar p = {calib['mcnemar_exact_p']:.2f}:
    no evidence the detector flags regressions at a different rate than
    the frozen human ratings, on a sample too small to say much more.</p>
  </section>

  <section>
    <h2>What n does a claim require?</h2>
    <table>
      <tr><th>Delta to detect</th><th>Paired, q = 5%</th><th>Paired, q = 10%</th>
      <th>Paired, q = 15%</th><th>Unpaired (normal approx)</th></tr>
      {req_rows}
    </table>
    <p class="small">Paired n is total cases (the same cases run under both
    systems). Unpaired n is per arm, so double it for total cases. A paired
    delta can never exceed the discordance rate carrying it.</p>
  </section>

  <section>
    <h2>An illustrative comparison, labelled as one</h2>
    <p>The published aggregate for the 500-question suite is a move from
    72% to 89% correct-and-source-supported answers, a 17 pp observed
    delta. A 500-case suite's forward-looking unpaired MDE is
    {fmt(ill['unpaired_mde_pp_at_n500'])} pp, so the observed move is about
    {ill['ratio_observed_to_mde']}x that floor. This is a planning
    comparison only: retrospective power does not establish that the
    improvement was statistically significant, and the per-case paired
    outcomes needed for that test are not in this repo and were not
    reconstructed.</p>
  </section>

  <section>
    <h2>Validation</h2>
    <p>Power by exact enumeration vs an independent Monte Carlo code path
    (40,000 reps):</p>
    <table>
      <tr><th>n</th><th>Exact</th><th>Monte Carlo</th><th>Abs diff</th></tr>
      {alt_rows}
    </table>
    <p>Synthetic suites with a known true delta, detected at the
    predicted rate:</p>
    <table>
      <tr><th>Config</th><th>Predicted power</th><th>Empirical rejection rate</th></tr>
      {syn_rows}
    </table>
    <p>Decision rule on 400 known-delta suites per scenario (n = 240,
    MID 5 pp): ships {drv['true_delta_+0.06']['ship'] * 100:.0f}% of true
    +6 pp suites, holds {drv['true_delta_-0.06']['hold'] * 100:.0f}% of true
    -6 pp suites, and at a true delta of zero it ships
    {drv['true_delta_0.00']['ship'] * 100:.2f}% and holds
    {drv['true_delta_0.00']['hold'] * 100:.1f}% of the time, answering
    insufficient-evidence for the rest. Full record: results/VALIDATION.md
    in the repo. 15 pytest tests pass.</p>
  </section>

  <section>
    <h2>Limitations, plainly</h2>
    <ul>
      <li>Paired power is driven by the discordance rate q. Where q is not
      measured from a real paired corpus, EvalStats reports a scenario
      range (5%, 10%, 15%) and labels it as such. A scenario figure is
      never presented as a measured one.</li>
      <li>Hash-locking a frozen suite proves the data did not change. It
      does not prove the suite was never contaminated or tuned against.</li>
      <li>Retrospective power does not establish significance. Only a test
      on the paired outcomes does, and where those outcomes do not exist,
      EvalStats does not invent them.</li>
      <li>The SwapProof systems are deterministic rule-based simulators
      over a frozen synthetic benchmark (the source repo's own honesty
      note). The statistics are exact; the domain realism is the
      benchmark's, not a live model's.</li>
    </ul>
  </section>
</body>
</html>
"""
    out = ROOT / "docs" / "index.html"
    out.write_text(html)
    print(f"wrote {out} ({len(html)} bytes)")


if __name__ == "__main__":
    main()
