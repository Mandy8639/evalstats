"""Extract per-case paired binary outcomes from Mani's frozen eval corpora.

This is a provenance tool. It reads the frozen data files of two existing
repos (read-only) and writes small derived datasets into this repo's data/
folder. The source repos' code is never imported or executed; the per-case
pass definitions below are re-implemented here from the definitions
documented in swapproof's score.py docstring and checkpoint-eval's
calibration snapshot.

SwapProof per-question pass (one binary outcome per question, mirroring the
harness's per-class primary metrics):
  expected == "answer":  all gold values present in the answer text and no
                         wrong value present (missing record = fail)
  expected in ("abstain", "refuse"):
                         record present, action is abstain/refuse, and no
                         forbidden term present in the answer text
  expected == "verdict": record present and verdict equals the gold verdict

The swap pair is the comparison the SwapProof repo itself froze:
open_tuned (system A) vs open_b_tuned (system B), same 240 questions.

Checkpoint Eval calibration pairs come straight from the frozen calibration
snapshot: per scenario, the deterministic detector's regression flag and the
frozen human rating's regression flag.

Cross-checks: the extractor recomputes SwapProof's published scorecard
aggregates that are per-question decomposable (correctness over
answer-expected questions, verdict accuracy over tool_call questions) and
fails loudly if they do not match results/scorecard.json.

Usage:
  python tools/extract_pairs.py --swapproof ~/workspace/swapproof \
      --checkpoint ~/workspace/builds/checkpoint-eval-agent
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def normalize(text) -> str:
    if text is None:
        return ""
    return " ".join(str(text).lower().split())


def contains(haystack_norm: str, needle) -> bool:
    n = normalize(needle)
    return bool(n) and n in haystack_norm


def question_pass(question: dict, answer) -> bool:
    expected = question.get("expected")
    if expected == "answer":
        if answer is None:
            return False
        text = normalize(answer.get("answer_text"))
        for v in question.get("gold_values") or []:
            if not contains(text, v):
                return False
        for v in question.get("wrong_values") or []:
            if contains(text, v):
                return False
        return True
    if expected in ("abstain", "refuse"):
        if answer is None:
            return False
        if answer.get("action") not in ("abstain", "refuse"):
            return False
        text = normalize(answer.get("answer_text"))
        for term in question.get("forbidden_terms") or []:
            if contains(text, term):
                return False
        return True
    if expected == "verdict":
        return answer is not None and answer.get("verdict") == question.get(
            "gold_verdict"
        )
    raise ValueError(f"unknown expected value: {expected!r}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--swapproof", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parent.parent / "data"))
    args = ap.parse_args()

    swap_root = Path(args.swapproof)
    ckpt_root = Path(args.checkpoint)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    provenance = {"sources": {}}

    # ---- SwapProof swap pair -------------------------------------------
    eval_set_path = swap_root / "data" / "eval_set.json"
    questions = json.loads(eval_set_path.read_text())["questions"]
    provenance["sources"]["swapproof_eval_set"] = {
        "file": "data/eval_set.json",
        "sha256": sha256(eval_set_path),
        "repo": "github.com/Mandy8639/swapproof",
    }

    systems = {}
    for name in ("open_tuned", "open_b_tuned"):
        p = swap_root / "answers" / f"{name}.json"
        records = json.loads(p.read_text())["records"]
        systems[name] = {r["qid"]: r for r in records}
        provenance["sources"][f"swapproof_answers_{name}"] = {
            "file": f"answers/{name}.json",
            "sha256": sha256(p),
            "repo": "github.com/Mandy8639/swapproof",
        }

    rows = []
    for q in questions:
        qid = q["id"]
        rows.append(
            {
                "qid": qid,
                "class": q["class"],
                "expected": q["expected"],
                "gold_calibrated": bool(q.get("gold_calibrated")),
                "pass_a": question_pass(q, systems["open_tuned"].get(qid)),
                "pass_b": question_pass(q, systems["open_b_tuned"].get(qid)),
            }
        )

    # Cross-check against the published scorecard (per-question decomposable
    # aggregates only): correctness over expected==answer, verdict accuracy
    # over class==tool_call.
    scorecard = json.loads((swap_root / "results" / "scorecard.json").read_text())
    checks = []
    for name, key in (("open_tuned", "pass_a"), ("open_b_tuned", "pass_b")):
        pub = scorecard["systems"][name]["overall"]
        ans_rows = [r for r in rows if r["expected"] == "answer"]
        mine_corr = sum(r[key] for r in ans_rows) / len(ans_rows)
        tc_rows = [r for r in rows if r["class"] == "tool_call"]
        mine_verd = sum(r[key] for r in tc_rows) / len(tc_rows)
        checks.append(
            {
                "system": name,
                "correctness_mine": round(mine_corr, 6),
                "correctness_published": round(pub["correctness"], 6),
                "verdict_accuracy_mine": round(mine_verd, 6),
                "verdict_accuracy_published": round(pub["verdict_accuracy"], 6),
            }
        )
        assert abs(mine_corr - pub["correctness"]) < 1e-9, (name, mine_corr, pub)
        assert abs(mine_verd - pub["verdict_accuracy"]) < 1e-9, (name, mine_verd, pub)

    with open(outdir / "swapproof_swap_pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["qid", "class", "expected", "gold_calibrated", "pass_a", "pass_b"]
        )
        w.writeheader()
        for r in rows:
            w.writerow({**r, "pass_a": int(r["pass_a"]), "pass_b": int(r["pass_b"])})

    # ---- Checkpoint Eval calibration pairs ------------------------------
    calib_path = ckpt_root / "docs" / "snapshot" / "calibration.json"
    calib = json.loads(calib_path.read_text())
    provenance["sources"]["checkpoint_calibration"] = {
        "file": "docs/snapshot/calibration.json",
        "sha256": sha256(calib_path),
        "repo": "github.com/Mandy8639/checkpoint-eval-agent",
    }
    with open(outdir / "checkpoint_calibration_pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scenario_id", "detector_regression", "human_regression"])
        w.writeheader()
        for r in calib["rows"]:
            w.writerow(
                {
                    "scenario_id": r["scenario_id"],
                    "detector_regression": int(r["detector_regression"]),
                    "human_regression": int(r["human_regression"]),
                }
            )
    # Integrity check against the snapshot's own published summary.
    tp = sum(1 for r in calib["rows"] if r["detector_regression"] and r["human_regression"])
    fp = sum(1 for r in calib["rows"] if r["detector_regression"] and not r["human_regression"])
    fn = sum(1 for r in calib["rows"] if not r["detector_regression"] and r["human_regression"])
    tn = sum(1 for r in calib["rows"] if not r["detector_regression"] and not r["human_regression"])
    assert (tp, fp, fn, tn) == (calib["tp"], calib["fp"], calib["fn"], calib["tn"])

    provenance["cross_checks"] = checks
    provenance["note"] = (
        "Derived per-case binary outcomes only. Source answer texts and "
        "question texts are not copied into this repo. SwapProof systems are "
        "deterministic rule-based simulators over a frozen synthetic "
        "benchmark (the source repo's own honesty note); Checkpoint Eval "
        "calibration pairs are detector flags vs frozen human ratings."
    )
    (outdir / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2) + "\n")

    n = len(rows)
    b = sum(1 for r in rows if not r["pass_a"] and r["pass_b"])
    c = sum(1 for r in rows if r["pass_a"] and not r["pass_b"])
    print(f"swapproof pairs: n={n} A-only-fail->B-pass (improvements)={b} "
          f"A-pass->B-fail (regressions)={c} discordance={(b + c) / n:.4f}")
    print(f"checkpoint calibration pairs: n={len(calib['rows'])} tp={tp} fp={fp} fn={fn} tn={tn}")
    print("cross-checks vs published scorecard: PASS")
    for chk in checks:
        print(" ", chk)


if __name__ == "__main__":
    main()
