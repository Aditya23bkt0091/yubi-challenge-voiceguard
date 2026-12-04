"""Continuous monitoring on top of per-call audits.

1. Agent-version drift: is a new agent build breaking policy more often than
   the baseline? Uses Wilson 95% intervals; alerts only when the intervals do
   not overlap (a conservative test that tolerates small samples).
2. QA sampling: a deterministic, hash-based random sample of PASS calls goes
   to human reviewers. Their findings give an unbiased estimate (with a
   confidence interval) of how many violations the auditor itself misses.
"""
from __future__ import annotations

import hashlib
import math


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _bad(row: dict) -> bool:
    return row["verdict"] in ("VIOLATION", "CRITICAL")


def version_drift(rows: list[dict], baseline: str | None = None, min_calls: int = 30) -> dict:
    by_v: dict[str, list[dict]] = {}
    for r in rows:
        by_v.setdefault(r["agent_version"], []).append(r)
    if not by_v:
        return {"baseline": None, "versions": []}
    baseline = baseline or max(by_v, key=lambda v: len(by_v[v]))
    base = by_v[baseline]
    b_k = sum(_bad(r) for r in base)
    b_lo, b_hi = wilson(b_k, len(base))
    out = []
    for v, rs in sorted(by_v.items()):
        k = sum(_bad(r) for r in rs)
        lo, hi = wilson(k, len(rs))
        # which policies got worse?
        drivers = []
        if v != baseline:
            pols = sorted({p for r in rs + base for p in r["policies_violated"]})
            for p in pols:
                kv = sum(p in r["policies_violated"] for r in rs)
                kb = sum(p in r["policies_violated"] for r in base)
                lo_v, _ = wilson(kv, len(rs))
                _, hi_b = wilson(kb, len(base))
                if lo_v > hi_b:
                    drivers.append({"policy": p, "rate": round(kv / len(rs), 4),
                                    "baseline_rate": round(kb / len(base), 4)})
        alert = v != baseline and len(rs) >= min_calls and lo > b_hi
        out.append({"version": v, "calls": len(rs), "violation_rate": round(k / len(rs), 4),
                    "ci95": [round(lo, 4), round(hi, 4)], "alert": alert,
                    "action": "PAUSE ROLLOUT - regression vs baseline" if alert else "ok",
                    "drivers": drivers})
    return {"baseline": baseline, "baseline_rate": round(b_k / len(base), 4),
            "baseline_ci95": [round(b_lo, 4), round(b_hi, 4)], "versions": out}


def qa_sample(rows: list[dict], rate: float = 0.05, salt: str = "voiceguard-qa") -> list[str]:
    """Deterministic sample of PASS calls for human QA (same input -> same sample)."""
    picked = []
    for r in rows:
        if r["verdict"] != "PASS":
            continue
        h = int(hashlib.sha256((salt + r["call_id"]).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        if h < rate:
            picked.append(r["call_id"])
    return sorted(picked)


def qa_miss_estimate(sample_ids: list[str], truth_by_id: dict[str, dict]) -> dict:
    """Simulate the human QA verdicts with ground truth -> estimated miss rate among PASS."""
    n = len(sample_ids)
    k = sum(1 for cid in sample_ids if truth_by_id.get(cid, {}).get("policies"))
    lo, hi = wilson(k, n)
    return {"sampled": n, "violations_found": k, "est_miss_rate": round(k / n, 4) if n else None,
            "ci95": [round(lo, 4), round(hi, 4)]}
