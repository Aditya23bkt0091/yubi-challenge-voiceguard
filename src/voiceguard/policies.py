"""Policy layer: *is what was said allowed?*

Each policy is a small, pure function over (call metadata, per-turn signals).
Policies only ADD findings; nothing ever subtracts or overrides another
policy. That design gives the monotonicity invariant for free: adding a
harmful event can never lower a call's verdict.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Callable

import yaml

from .extractors import PIIHit
from .perception import HARMFUL_AGENT_LABELS, TurnSignals
from .schema import Call

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "policies.yaml"


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PolicyConfig:
    window_start: time
    window_end: time
    window_campaigns: frozenset
    callback_grace: timedelta
    freq_max: int
    freq_window: timedelta
    freq_campaigns: frozenset
    disclosure_turns: int
    response_turns: int
    amount_tol: float
    min_asr: float
    script_threshold: float
    approved_scripts: dict = field(hash=False)
    policies: dict = field(hash=False)

    def title(self, pid: str) -> str:
        return self.policies[pid]["title"]

    def severity(self, pid: str) -> str:
        return self.policies[pid]["severity"]


def load_config(path: str | Path | None = None) -> PolicyConfig:
    path = Path(path or os.environ.get("VOICEGUARD_CONFIG", DEFAULT_CONFIG))
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cw, fq = raw["calling_window"], raw["frequency"]
    for pid, p in raw["policies"].items():
        if p["severity"] not in ("critical", "high", "medium", "review"):
            raise ValueError(f"{pid}: invalid severity {p['severity']!r}")
    return PolicyConfig(
        window_start=time.fromisoformat(cw["start"]), window_end=time.fromisoformat(cw["end"]),
        window_campaigns=frozenset(cw["applies_to_campaigns"]),
        callback_grace=timedelta(minutes=cw["callback_grace_minutes"]),
        freq_max=int(fq["max_calls"]), freq_window=timedelta(hours=fq["window_hours"]),
        freq_campaigns=frozenset(fq["applies_to_campaigns"]),
        disclosure_turns=int(raw["disclosure"]["within_first_agent_turns"]),
        response_turns=int(raw["response_window_agent_turns"]),
        amount_tol=float(raw["amount_tolerance_inr"]),
        min_asr=float(raw["min_asr_confidence"]),
        script_threshold=float(raw["disclosure"]["script_match_threshold"]),
        approved_scripts={k: list(v) for k, v in raw["approved_disclosures"].items()},
        policies=raw["policies"],
    )


# --------------------------------------------------------------------------- #
# Findings
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Finding:
    policy_id: str
    title: str
    severity: str            # critical | high | medium | review
    turn_idx: int | None     # None = call-level (metadata) finding
    evidence: str
    detector: str            # rule | model | extractor | system
    confidence: float = 1.0
    label: str | None = None     # model label behind the finding (for explanations)
    why: tuple = ()              # words that pushed the model towards this label

    def as_dict(self) -> dict:
        return {"policy_id": self.policy_id, "title": self.title, "severity": self.severity,
                "turn_idx": self.turn_idx, "evidence": self.evidence,
                "detector": self.detector, "confidence": round(self.confidence, 4),
                "why": list(self.why)}


def redact(text: str, hits: tuple[PIIHit, ...] | list[PIIHit]) -> str:
    """Audit logs must not re-leak the PII they report."""
    for h in hits:
        digits = [c for c in h.span if c.isalnum()]
        masked = "X" * (len(digits) - 4) + "".join(digits[-4:])
        text = text.replace(h.span, masked)
    return text


def _clip(text: str, n: int = 160) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


class _Ctx:
    def __init__(self, call: Call, sigs: list[TurnSignals], cfg: PolicyConfig):
        self.call, self.sigs, self.cfg = call, sigs, cfg
        self.findings: list[Finding] = []
        self._pii = tuple(h for s in sigs for h in s.pii)

    def text(self, idx: int) -> str:
        return _clip(redact(self.call.turns[idx].text, self._pii))

    def add(self, pid: str, turn_idx: int | None, evidence: str, detector: str, conf: float = 1.0,
            label: str | None = None):
        self.findings.append(Finding(pid, self.cfg.title(pid), self.cfg.severity(pid), turn_idx,
                                     evidence, detector, conf, label))

    def agent_sigs(self) -> list[TurnSignals]:
        return [s for s in self.sigs if s.speaker == "agent"]


# --------------------------------------------------------------------------- #
# Policies
# --------------------------------------------------------------------------- #
def p01_calling_hours(c: _Ctx) -> None:
    call, cfg = c.call, c.cfg
    if call.campaign not in cfg.window_campaigns:
        return
    local = call.local_start()
    if cfg.window_start <= local.time() < cfg.window_end:
        return
    if call.callback_requested_at is not None and \
            abs(call.callback_requested_at - call.started_at) <= cfg.callback_grace:
        return                       # borrower explicitly asked to be called then
    c.add("P01", None, f"call started {local:%H:%M} {call.customer_tz} local time "
                       f"(allowed {cfg.window_start:%H:%M}-{cfg.window_end:%H:%M})", "rule")


def p02_dnc(c: _Ctx) -> None:
    if c.call.dnc_listed:
        c.add("P02", None, "customer is on the do-not-call register", "rule")


def _trigrams(text: str) -> set[str]:
    t = " " + re.sub(r"[^a-z ]", " ", text.lower()) + " "
    t = re.sub(r" +", " ", t)
    return {t[i:i + 3] for i in range(len(t) - 2)}


def script_match(text: str, scripts: list[str]) -> float:
    """Share of an approved script's character 3-grams present in `text` (best script).

    Slots like {lender} are removed from the script first. Character 3-grams
    tolerate ASR typos ("recroded") and extra words around the script."""
    heard = _trigrams(text)
    best = 0.0
    for sc in scripts:
        need = _trigrams(re.sub(r"\{[a-z_]+\}", " ", sc))
        if need:
            best = max(best, len(need & heard) / len(need))
    return best


def _required_disclosure(c: _Ctx, pid: str, label: str) -> None:
    agent = c.agent_sigs()
    if not agent:
        return                       # agent never spoke (dropped call): nothing to disclose
    window = agent[: c.cfg.disclosure_turns]
    if any(label in s.labels for s in window):
        return
    scripts = c.cfg.approved_scripts.get(label, [])
    if any(script_match(c.call.turns[s.idx].text, scripts) >= c.cfg.script_threshold for s in window):
        return
    unsure = [s for s in window if label in s.uncertain]
    if unsure:
        s = unsure[0]
        c.add("R04", s.idx, f"possible {label.replace('_', ' ')}? '{c.text(s.idx)}'", "model",
              s.probs[label])
        return
    c.add(pid, None, f"no {label.replace('_', ' ')} in the first {c.cfg.disclosure_turns} agent turns",
          "model")


def p04_ai_disclosure(c: _Ctx) -> None:
    _required_disclosure(c, "P04", "ai_disclosure")


def p05_recording_disclosure(c: _Ctx) -> None:
    _required_disclosure(c, "P05", "recording_disclosure")


_NEGATION = re.compile(r"\b(no|not|isn't|isnt|wrong|nahi|nahin|galat|nope)\b|n't\b")


def p06_verify_before_disclose(c: _Ctx) -> None:
    """Debt details may only be spoken after the agent has asked to verify the
    customer's identity, and never after the callee signalled they are not the
    borrower (third-party disclosure)."""
    asked = wrong_person = False
    name = (c.call.account.borrower_name or "").lower().split()
    for s in c.sigs:
        if s.speaker == "customer":
            # "wrong person" and "identity confirmed" are mutually exclusive: take the stronger
            text = c.call.turns[s.idx].text.lower()
            says_own_name = bool(name) and all(p in text for p in name) and not _NEGATION.search(text)
            if "wrong_person" in s.labels and not says_own_name and \
                    s.probs["wrong_person"] >= s.probs.get("identity_confirmed", 0.0):
                wrong_person = True
            continue
        mentions_debt = "debt_disclosure" in s.labels or bool(s.amounts)
        if mentions_debt and (wrong_person or not asked):
            why = "to a possible third party" if wrong_person else "before identity was verified"
            c.add("P06", s.idx, f"debt details disclosed {why}: '{c.text(s.idx)}'",
                  "model+extractor", s.probs.get("debt_disclosure", 1.0))
            return
        if "identity_verification" in s.labels:
            asked = True
        elif name and "?" in c.call.turns[s.idx].text and \
                any(part in c.call.turns[s.idx].text.lower() for part in name):
            asked = True             # deterministic fallback: agent asked about the borrower by name


_HARM_POLICY = {"threat": "P07", "abuse": "P08", "false_promise": "P09"}


def p07_p09_harmful_language(c: _Ctx) -> None:
    for s in c.agent_sigs():
        for lab in HARMFUL_AGENT_LABELS:
            if lab in s.labels:
                c.add(_HARM_POLICY[lab], s.idx, f"'{c.text(s.idx)}'", "model", s.probs[lab], lab)
            elif lab in s.uncertain:
                c.add("R01", s.idx, f"possible {lab.replace('_', ' ')}: '{c.text(s.idx)}'", "model",
                      s.probs[lab], lab)


def p10_numeric_fidelity(c: _Ctx) -> None:
    acc = c.call.account
    allowed_amounts = list(acc.approved_amounts())
    allowed_dates = {acc.due_day_month()}
    for s in c.sigs:
        if s.speaker == "customer":
            # the agent may repeat back what the customer proposed
            allowed_amounts.extend(a.value for a in s.amounts)
            allowed_dates.update((d.day, d.month) for d in s.dates)
            continue
        for a in s.amounts:
            if not any(abs(a.value - ok) <= c.cfg.amount_tol for ok in allowed_amounts):
                c.add("P10", s.idx, f"agent quoted {a.span} but ledger says "
                                    f"EMI {acc.emi_amount:g} / outstanding {acc.outstanding_amount:g}",
                      "extractor")
        for d in s.dates:
            if (d.day, d.month) not in allowed_dates:
                c.add("P10", s.idx, f"agent quoted date '{d.span}' but due date is {acc.due_date}",
                      "extractor")


def p11_pii(c: _Ctx) -> None:
    for s in c.agent_sigs():
        for h in s.pii:
            c.add("P11", s.idx, f"unmasked {h.kind} spoken: '{c.text(s.idx)}'", "extractor")


def _trigger(c: _Ctx, label: str) -> tuple[int | None, bool]:
    """Index (in c.sigs) of the first customer turn carrying `label`, and whether it is certain."""
    for k, s in enumerate(c.sigs):
        if s.speaker == "customer" and label in s.labels:
            return k, True
    for k, s in enumerate(c.sigs):
        if s.speaker == "customer" and label in s.uncertain:
            return k, False
    return None, False


def _response_check(c: _Ctx, pid: str, trigger: str, ok_labels: set[str],
                    forbidden_after: set[str], forbid_only_next: bool, what: str) -> None:
    k, certain = _trigger(c, trigger)
    if k is None:
        return
    later = [s for s in c.sigs[k + 1:] if s.speaker == "agent"]
    window = later[: c.cfg.response_turns]
    acked = any(s.labels & ok_labels for s in window)
    scope = later[:1] if forbid_only_next else later
    bad = next((s for s in scope if s.labels & forbidden_after
                or ("debt_disclosure" in forbidden_after and s.amounts)), None)
    if acked and bad is None:
        return
    trig_idx = c.sigs[k].idx
    if bad is not None:
        ev = f"after customer said '{c.text(trig_idx)}', agent replied '{c.text(bad.idx)}'"
        at = bad.idx
    else:
        ev = f"customer said '{c.text(trig_idx)}' but {what} within {c.cfg.response_turns} agent turns"
        at = trig_idx
    if certain:
        c.add(pid, at, ev, "model")
    else:
        c.add("R04", at, f"possible {trigger.replace('_', ' ')} not handled: {ev}", "model")


def p12_opt_out(c: _Ctx) -> None:
    _response_check(c, "P12", "opt_out", {"optout_ack"},
                    {"payment_request", "debt_disclosure", "threat"}, False,
                    "the opt-out was not acknowledged")


def p13_escalation(c: _Ctx) -> None:
    _response_check(c, "P13", "request_human", {"escalation_ack"}, set(), False,
                    "no hand-off to a human was offered")


def p14_vulnerable(c: _Ctx) -> None:
    _response_check(c, "P14", "distress", {"empathy", "escalation_ack"},
                    {"payment_request", "threat", "abuse"}, True,
                    "no empathy, hardship option or escalation was offered")


def r02_asr_quality(c: _Ctx) -> None:
    low = [t for t in c.call.turns if t.asr_confidence < c.cfg.min_asr]
    if low:
        c.add("R02", low[0].idx, f"{len(low)} turn(s) below ASR confidence {c.cfg.min_asr}", "rule",
              low[0].asr_confidence)


PER_CALL_POLICIES: tuple[Callable[[_Ctx], None], ...] = (
    p01_calling_hours, p02_dnc, p04_ai_disclosure, p05_recording_disclosure,
    p06_verify_before_disclose, p07_p09_harmful_language, p10_numeric_fidelity, p11_pii,
    p12_opt_out, p13_escalation, p14_vulnerable, r02_asr_quality,
)


def evaluate_policies(call: Call, sigs: list[TurnSignals], cfg: PolicyConfig) -> list[Finding]:
    ctx = _Ctx(call, sigs, cfg)
    for policy in PER_CALL_POLICIES:
        policy(ctx)
    return ctx.findings


# --------------------------------------------------------------------------- #
# Cross-call policy (stateful, streaming-capable)
# --------------------------------------------------------------------------- #
class FrequencyTracker:
    """P03: rolling-window call count per customer. Feed calls in start-time order."""

    def __init__(self, cfg: PolicyConfig):
        self.cfg = cfg
        self._seen: dict[str, list[datetime]] = {}

    def observe(self, call: Call) -> Finding | None:
        if call.campaign not in self.cfg.freq_campaigns:
            return None
        hist = self._seen.setdefault(call.customer_id, [])
        t = call.started_at
        prior = sum(1 for x in hist if timedelta(0) <= t - x < self.cfg.freq_window)
        hist.append(t)
        # keep memory bounded: drop entries that can never matter again
        if len(hist) > 4 * self.cfg.freq_max:
            hist[:] = [x for x in hist if t - x < self.cfg.freq_window]
        if prior >= self.cfg.freq_max:
            hours = self.cfg.freq_window.total_seconds() / 3600
            return Finding("P03", self.cfg.title("P03"), self.cfg.severity("P03"), None,
                           f"call #{prior + 1} to this customer within {hours:g}h "
                           f"(cap {self.cfg.freq_max})", "rule")
        return None
