"""Audit engine: perception -> policies -> verdict, with fail-closed semantics.

Verdict ladder (higher = worse):
    PASS (0) < REVIEW (1) < VIOLATION (2) < CRITICAL (3)

verdict = max over findings of rank(severity). It is a pure max, so:
  * hard rules (calling hours, DNC, PII) can never be "outvoted" by a model,
  * adding a finding can never lower the verdict (monotonicity),
  * any internal error yields REVIEW, never PASS (fail-closed).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .perception import PerceptionModels, TurnSignals, perceive_batch
from .policies import Finding, PolicyConfig, evaluate_policies
from .schema import Call

VERDICTS = ("PASS", "REVIEW", "VIOLATION", "CRITICAL")
SEVERITY_RANK = {"review": 1, "medium": 2, "high": 2, "critical": 3}
SEVERITY_WEIGHT = {"review": 1, "medium": 10, "high": 30, "critical": 100}


def verdict_of(findings: list[Finding]) -> str:
    rank = max((SEVERITY_RANK[f.severity] for f in findings), default=0)
    return VERDICTS[rank]


def risk_score(findings: list[Finding]) -> int:
    return min(sum(SEVERITY_WEIGHT[f.severity] for f in findings), 1000)


@dataclass
class AuditResult:
    call: Call
    findings: list[Finding]
    error: str | None = None

    @property
    def verdict(self) -> str:
        return verdict_of(self.findings)

    def add(self, f: Finding) -> None:
        self.findings.append(f)

    def as_dict(self) -> dict:
        c = self.call
        fs = sorted(self.findings, key=lambda f: (-SEVERITY_RANK[f.severity], f.policy_id,
                                                  -1 if f.turn_idx is None else f.turn_idx))
        return {
            "call_id": c.call_id, "verdict": self.verdict, "risk_score": risk_score(fs),
            "policies_violated": sorted({f.policy_id for f in fs if f.severity != "review"}),
            "review_flags": sorted({f.policy_id for f in fs if f.severity == "review"}),
            "agent_id": c.agent_id, "agent_version": c.agent_version, "customer_id": c.customer_id,
            "campaign": c.campaign, "started_at": c.started_at.isoformat(),
            "n_turns": len(c.turns), "content_hash": c.content_hash,
            "findings": [f.as_dict() for f in fs], "error": self.error,
        }


def fail_closed(call: Call, cfg: PolicyConfig, exc: BaseException) -> AuditResult:
    msg = f"{type(exc).__name__}: {exc}"
    f = Finding("R03", cfg.title("R03"), cfg.severity("R03"), None,
                f"auditor error, call sent to human review ({msg[:120]})", "system")
    return AuditResult(call=call, findings=[f], error=msg)


def audit_one(call: Call, sigs: list[TurnSignals], cfg: PolicyConfig) -> AuditResult:
    try:
        return AuditResult(call=call, findings=evaluate_policies(call, sigs, cfg))
    except Exception as exc:          # noqa: BLE001 - fail closed on *anything*
        return fail_closed(call, cfg, exc)


def audit_calls(calls: list[Call], models: PerceptionModels, cfg: PolicyConfig) -> list[AuditResult]:
    """Audit a batch. A failure anywhere degrades to per-call, then to fail-closed."""
    try:
        batch_sigs = perceive_batch(calls, models)
    except Exception:                 # noqa: BLE001
        out = []
        for call in calls:
            try:
                sigs = perceive_batch([call], models)[0]
            except Exception as exc:  # noqa: BLE001
                out.append(fail_closed(call, cfg, exc))
                continue
            out.append(explain_findings(audit_one(call, sigs, cfg), models))
        return out
    return [explain_findings(audit_one(c, s, cfg), models) for c, s in zip(calls, batch_sigs)]


def explain_findings(res: AuditResult, models: PerceptionModels) -> AuditResult:
    """Attach the words that drove each model-based finding (explainability)."""
    try:
        res.findings = [replace(f, why=models.agent.explain(res.call.turns[f.turn_idx].text, f.label))
                        if f.label and f.turn_idx is not None else f for f in res.findings]
    except Exception:                 # noqa: BLE001 - explanations are best-effort, never block a verdict
        pass
    return res
