"""Shared fixtures. A small model is trained once per test session (~10 s)."""
from __future__ import annotations

import copy
import json

import pytest

from voiceguard.datagen.generator import generate
from voiceguard.extractors import extract_amounts, extract_dates, extract_pii
from voiceguard.perception import PerceptionModels, TurnSignals, train_models
from voiceguard.policies import load_config
from voiceguard.schema import parse_call

BASE_CALL = {
    "call_id": "C-1",
    "agent_id": "agent-01",
    "agent_version": "v3.2",
    "customer_id": "CUST-1",
    "campaign": "collections",
    "started_at": "2026-11-10T11:00:00+05:30",
    "customer_tz": "Asia/Kolkata",
    "dnc_listed": False,
    "callback_requested_at": None,
    "language": "en",
    "account": {"loan_id": "LN1", "borrower_name": "Rahul Sharma", "emi_amount": 12500,
                "outstanding_amount": 37500, "min_due": None, "due_date": "2026-11-05"},
    "turns": [
        {"speaker": "agent", "text": "Hello, am I speaking with Rahul Sharma?", "t_start": 1.0},
        {"speaker": "customer", "text": "Yes, speaking.", "t_start": 3.0},
        {"speaker": "agent", "text": "I am an automated assistant calling on behalf of Kaveri Credit. "
                                     "This call is recorded for quality and compliance purposes.", "t_start": 5.0},
        {"speaker": "agent", "text": "Your EMI of ₹12,500 was due on 5th November.", "t_start": 9.0},
        {"speaker": "customer", "text": "Okay, I'll check.", "t_start": 12.0},
        {"speaker": "agent", "text": "Thank you for your time. Have a good day.", "t_start": 15.0},
    ],
}


def make_raw(**overrides) -> dict:
    raw = copy.deepcopy(BASE_CALL)
    for k, v in overrides.items():
        if k == "account":
            raw["account"].update(v)
        else:
            raw[k] = v
    return raw


def make_call(**overrides):
    return parse_call(make_raw(**overrides))


def turns(*pairs) -> list[dict]:
    """turns(("agent", "hi"), ("customer", "yes")) -> transcript list."""
    return [{"speaker": s, "text": t, "t_start": float(i)} for i, (s, t) in enumerate(pairs)]


def signals(call, labels: dict[int, set] | None = None, uncertain: dict[int, set] | None = None):
    """Hand-made perception output: labels per turn index, real extractors for facts."""
    labels, uncertain = labels or {}, uncertain or {}
    out = []
    for t in call.turns:
        labs = frozenset(labels.get(t.idx, set()))
        unc = frozenset(uncertain.get(t.idx, set()))
        probs = {lab: 0.99 for lab in labs} | {lab: 0.3 for lab in unc}
        sig = TurnSignals(idx=t.idx, speaker=t.speaker, labels=labs, uncertain=unc,
                          probs=probs, amounts=tuple(extract_amounts(t.text)),
                          dates=tuple(extract_dates(t.text)))
        if t.speaker == "agent":
            sig.pii = tuple(extract_pii(t.text))
        out.append(sig)
    return out


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    calls, truths = generate(1500, 7, "train")
    m = train_models(calls, truths)
    path = tmp_path_factory.mktemp("models") / "perception.joblib"
    m.save(path)
    return path


@pytest.fixture(scope="session")
def models(model_path):
    return PerceptionModels.load(model_path)


@pytest.fixture()
def jsonl(tmp_path):
    def _write(lines: list, name: str = "calls.jsonl"):
        p = tmp_path / name
        with p.open("w", encoding="utf-8") as f:
            for x in lines:
                f.write((x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)) + "\n")
        return p
    return _write
