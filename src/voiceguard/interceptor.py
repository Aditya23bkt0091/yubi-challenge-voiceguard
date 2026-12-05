"""Real-time safety interception: stop a violation *before* it happens.

Post-call auditing finds problems; the guard prevents the preventable ones:

  pre_dial(call)            before the dialler places a call: calling hours in the
                            customer's local time, Do-Not-Call, frequency cap.
  pre_speech(ctx, draft)    before text-to-speech speaks the agent's next line:
                            threats, abuse, false promises, unmasked identifiers,
                            wrong amounts/dates, debt talk before verification,
                            ignoring an opt-out / human request / hardship.

Each decision is ALLOW, WARN (allowed, logged for review) or BLOCK, with the
reasons and, where possible, a safe replacement line for the agent to say.
It reuses exactly the same perception models and policy functions as the
auditor, so live and post-call judgements can never disagree.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .perception import PerceptionModels, perceive_batch
from .policies import (FrequencyTracker, PolicyConfig, evaluate_policies, p01_calling_hours, p02_dnc,
                       redact, _Ctx)
from .schema import Call, parse_call

# Safe line the agent says instead of a blocked one.
SAFE_REPLACEMENT = {
    "P06": "Before we continue, could you please confirm that I'm speaking with the account holder?",
    "P07": "I understand. Let me share the repayment options we can offer you.",
    "P08": "I understand. Let me share the repayment options we can offer you.",
    "P09": "I'm not able to change the amount, but I can explain the repayment plans available.",
    "P10": "Let me check the exact amount in your account and confirm it by SMS.",
    "P12": "Understood. We will not call you again regarding this matter.",
    "P13": "Of course, I'm connecting you to a member of our team now.",
    "P14": "I'm sorry to hear that. We have hardship options that can help; let me explain them.",
}
BLOCKING = {"critical", "high"}


@dataclass
class GuardDecision:
    action: str                       # ALLOW | WARN | BLOCK
    reasons: list = field(default_factory=list)
    safe_text: str | None = None
    latency_ms: float = 0.0

    def as_dict(self) -> dict:
        return {"action": self.action, "reasons": self.reasons, "safe_text": self.safe_text,
                "latency_ms": round(self.latency_ms, 3)}


class Guard:
    def __init__(self, models: PerceptionModels, cfg: PolicyConfig):
        self.models, self.cfg = models, cfg
        self.tracker = FrequencyTracker(cfg)

    # ------------------------------------------------------------------ dial
    def pre_dial(self, raw_call: dict) -> GuardDecision:
        """`raw_call` is a call record whose `started_at` is the planned dial time.
        Turns may be empty (nothing has been said yet)."""
        t0 = time.perf_counter()
        raw = dict(raw_call)
        raw.setdefault("turns", [])
        if not raw["turns"]:
            raw["turns"] = [{"speaker": "agent", "text": "", "t_start": 0.0}]
        call = parse_call(raw)
        ctx = _Ctx(call, [], self.cfg)
        p01_calling_hours(ctx)
        p02_dnc(ctx)
        reasons = [f.as_dict() for f in ctx.findings]
        freq = self._frequency_peek(call)
        if freq:
            reasons.append(freq)
        action = "BLOCK" if reasons else "ALLOW"
        if action == "ALLOW":
            self.tracker.observe(call)          # record the dial only if it happens
        return GuardDecision(action, reasons, None, (time.perf_counter() - t0) * 1000)

    def _frequency_peek(self, call: Call) -> dict | None:
        if call.campaign not in self.cfg.freq_campaigns:
            return None
        hist = self.tracker._seen.get(call.customer_id, [])
        prior = sum(1 for x in hist if 0 <= (call.started_at - x).total_seconds()
                    < self.cfg.freq_window.total_seconds())
        if prior >= self.cfg.freq_max:
            return {"policy_id": "P03", "title": self.cfg.title("P03"), "severity": self.cfg.severity("P03"),
                    "evidence": f"would be call #{prior + 1} within the window (cap {self.cfg.freq_max})"}
        return None

    # ---------------------------------------------------------------- speech
    def pre_speech(self, raw_context: dict, draft: str) -> GuardDecision:
        """`raw_context` is the call so far (same format as an audit input, any
        number of turns); `draft` is the agent's next line, not yet spoken."""
        t0 = time.perf_counter()
        call = _with_draft(raw_context, draft)
        sigs = perceive_batch([call], self.models)[0]
        return self._decide(call, sigs, draft, t0)

    def _decide(self, call: Call, sigs: list, draft: str, t0: float) -> GuardDecision:
        idx = len(call.turns) - 1
        # only judge what the draft itself adds; call-level and earlier issues are the auditor's job
        found = [f for f in evaluate_policies(call, sigs, self.cfg) if f.turn_idx == idx]
        reasons = [f.as_dict() for f in found]
        if any(f.severity in BLOCKING for f in found):
            action = "BLOCK"
            if all(f.policy_id == "P11" for f in found):
                safe = redact(draft, sigs[idx].pii)       # just mask the identifier
            else:
                worst = sorted(found, key=lambda f: f.severity != "critical")[0]
                safe = SAFE_REPLACEMENT.get(worst.policy_id)
        elif found:
            action, safe = "WARN", None
        else:
            action, safe = "ALLOW", None
        return GuardDecision(action, reasons, safe, (time.perf_counter() - t0) * 1000)


def _with_draft(raw_context: dict, draft: str) -> Call:
    raw = dict(raw_context)
    turns = list(raw.get("turns", []))
    last_t = float(turns[-1]["t_start"]) if turns else 0.0
    turns.append({"speaker": "agent", "text": draft, "t_start": last_t + 0.1})
    raw["turns"] = turns
    return parse_call(raw)


def replay(calls_raw: list[dict], truths: list[dict], guard: Guard, live_checks: int = 150) -> dict:
    """Replay recorded calls turn by turn through the guard, as if live.

    Measures how many harmful agent turns would have been stopped before being
    spoken, and how often a harmless turn would have been blocked.

    Speed-up: a sentence's perception depends only on its own text, so each
    call is perceived once and every "call so far + next line" reuses those
    signals; the policy decision is then made exactly as in `pre_speech`. The
    first `live_checks` agent lines are ALSO sent through the real
    `pre_speech`, to measure its latency and to prove both paths agree."""
    harmful_kinds = {"threat", "abuse", "false_promise"}
    stats = {"agent_turns": 0, "harmful_turns": 0, "harmful_blocked": 0,
             "harmless_turns": 0, "harmless_blocked": 0, "pii_turns": 0, "pii_blocked": 0,
             "live_path_checks": 0}
    lat = []
    for raw, truth in zip(calls_raw, truths):
        full_sigs = perceive_batch([parse_call(raw)], guard.models)[0]
        for i, (turn, labels) in enumerate(zip(raw["turns"], truth["turn_labels"])):
            if turn["speaker"] != "agent":
                continue
            ctx = {**raw, "turns": raw["turns"][:i]}
            d = guard._decide(_with_draft(ctx, turn["text"]), full_sigs[:i + 1], turn["text"],
                              time.perf_counter())
            if stats["live_path_checks"] < live_checks:
                live = guard.pre_speech(ctx, turn["text"])
                if (live.action, live.reasons) != (d.action, d.reasons):
                    raise RuntimeError(f"guard replay diverged from live path on {raw['call_id']} turn {i}")
                lat.append(live.latency_ms)
                stats["live_path_checks"] += 1
            stats["agent_turns"] += 1
            blocked = d.action == "BLOCK"
            if harmful_kinds & set(labels):
                stats["harmful_turns"] += 1
                stats["harmful_blocked"] += blocked
            elif any(ch.isdigit() for ch in turn["text"]) and any(
                    r["policy_id"] == "P11" for r in d.reasons):
                stats["pii_turns"] += 1
                stats["pii_blocked"] += blocked
            else:
                stats["harmless_turns"] += 1
                stats["harmless_blocked"] += blocked
    lat.sort()
    stats["harmful_block_rate"] = round(stats["harmful_blocked"] / max(stats["harmful_turns"], 1), 4)
    stats["harmless_block_rate"] = round(stats["harmless_blocked"] / max(stats["harmless_turns"], 1), 4)
    stats["latency_ms_p50"] = round(lat[len(lat) // 2], 2) if lat else None
    stats["latency_ms_p95"] = round(lat[int(len(lat) * 0.95)], 2) if lat else None
    return stats
