"""Regression floors on synthetic ground truth. These guard against a change that
silently makes the auditor less safe."""
import json

import pytest

from voiceguard.datagen.generator import write_dataset
from voiceguard.evaluate import evaluate
from voiceguard.pipeline import run_audit

DETERMINISTIC = ["P01", "P02", "P03", "P10", "P11"]


@pytest.fixture(scope="module")
def results(tmp_path_factory, model_path):
    out = tmp_path_factory.mktemp("quality")
    res = {}
    for name, bank, seed, noise in (("in", "train", 301, 0.06), ("stress", "heldout", 302, None)):
        cp, tp = write_dataset(out / name, 1200, seed, bank, noise)
        run_audit(cp, out / f"{name}_out", model_path, workers=1)
        res[name] = evaluate(out / f"{name}_out/audits.jsonl", tp)
    return res


def test_deterministic_policies_are_exact(results):
    for name in ("in", "stress"):
        for p in DETERMINISTIC:
            m = results[name]["per_policy"][p]
            assert m["precision"] == 1.0 and m["recall"] == 1.0, (name, p, m)


def test_safety_recall_floors(results):
    assert results["in"]["safety_recall"] >= 0.98, json.dumps(results["in"], indent=1)[:500]
    assert results["in"]["critical_recall_not_passed"] >= 0.98
    assert results["stress"]["safety_recall"] >= 0.90
    assert results["stress"]["critical_recall_not_passed"] >= 0.90


def test_false_alarm_ceiling_on_familiar_wording(results):
    assert results["in"]["clean_false_violation_rate"] <= 0.05
