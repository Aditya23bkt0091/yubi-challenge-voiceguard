"""Score audits against ground truth (synthetic data only).

Reports, per policy: precision, recall, F1 with Wilson 95% intervals, plus
the two numbers that matter most for safety:
  * safety recall  - share of violating calls that were NOT marked PASS
  * silent misses  - violating calls marked PASS (the failure we must minimise)
"""
from __future__ import annotations

import json
from pathlib import Path

from .monitor import qa_miss_estimate, qa_sample, wilson

CRITICAL = {"P02", "P06", "P07", "P08", "P11"}
DETECTOR = {"P01": "rule", "P02": "rule", "P03": "rule", "P10": "extractor", "P11": "extractor",
            "P04": "model+script", "P05": "model+script", "P06": "model+rule",
            "P07": "model", "P08": "model", "P09": "model", "P12": "model+rule",
            "P13": "model+rule", "P14": "model+rule"}


def _load(path: str | Path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {(d := json.loads(line))["call_id"]: d for line in f if line.strip()}


def evaluate(audits_path: str | Path, truth_path: str | Path) -> dict:
    aud, tru = _load(audits_path), _load(truth_path)
    ids = sorted(set(aud) & set(tru))
    pols = sorted({p for i in ids for p in tru[i]["policies"]} |
                  {p for i in ids for p in aud[i]["policies_violated"]})
    per_policy = {}
    for p in pols:
        tp = sum(1 for i in ids if p in tru[i]["policies"] and p in aud[i]["policies_violated"])
        fp = sum(1 for i in ids if p not in tru[i]["policies"] and p in aud[i]["policies_violated"])
        fn = sum(1 for i in ids if p in tru[i]["policies"] and p not in aud[i]["policies_violated"])
        caught_any = sum(1 for i in ids if p in tru[i]["policies"] and aud[i]["verdict"] != "PASS")
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if prec is not None and rec is not None else None)
        per_policy[p] = {
            "detector": DETECTOR.get(p, "?"), "support": tp + fn, "tp": tp, "fp": fp, "fn": fn,
            "precision": None if prec is None else round(prec, 4),
            "recall": None if rec is None else round(rec, 4),
            "f1": None if f1 is None else round(f1, 4),
            "recall_ci95": [round(x, 4) for x in wilson(tp, tp + fn)],
            "precision_ci95": [round(x, 4) for x in wilson(tp, tp + fp)],
            "not_passed_rate": round(caught_any / (tp + fn), 4) if tp + fn else None,
        }
    violating = [i for i in ids if tru[i]["policies"]]
    clean = [i for i in ids if not tru[i]["policies"]]
    silent = [i for i in violating if aud[i]["verdict"] == "PASS"]
    crit = [i for i in ids if set(tru[i]["policies"]) & CRITICAL]
    crit_caught = [i for i in crit if aud[i]["verdict"] != "PASS"]
    false_alarm = [i for i in clean if aud[i]["verdict"] in ("VIOLATION", "CRITICAL")]
    clean_review = [i for i in clean if aud[i]["verdict"] == "REVIEW"]
    qa = qa_sample([aud[i] for i in ids])
    true_pass_miss = len(silent) / max(sum(1 for i in ids if aud[i]["verdict"] == "PASS"), 1)
    return {
        "calls": len(ids), "violating_calls": len(violating), "clean_calls": len(clean),
        "safety_recall": round(1 - len(silent) / max(len(violating), 1), 4),
        "safety_recall_ci95": [round(x, 4) for x in wilson(len(violating) - len(silent), len(violating))],
        "silent_misses": len(silent),
        "critical_recall_not_passed": round(len(crit_caught) / max(len(crit), 1), 4),
        "clean_false_violation_rate": round(len(false_alarm) / max(len(clean), 1), 4),
        "clean_sent_to_review_rate": round(len(clean_review) / max(len(clean), 1), 4),
        "per_policy": per_policy,
        "qa_sampling": {**qa_miss_estimate(qa, tru), "true_miss_rate_among_pass": round(true_pass_miss, 4)},
        "silent_miss_examples": silent[:10],
    }
