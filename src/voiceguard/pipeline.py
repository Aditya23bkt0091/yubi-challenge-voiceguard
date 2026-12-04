"""Batch + streaming pipeline.

Guarantees (each one is tested in tests/test_invariants.py):
  * Conservation: every input line ends up in exactly one bucket
      lines_in == audited + quarantined + exact_duplicates
  * Idempotency: re-sending the same call (same content) is counted once
  * Determinism: output bytes do not depend on worker count or input order
  * Fail-closed: an error auditing a call yields REVIEW, never PASS
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

from .engine import AuditResult, audit_calls
from .perception import PerceptionModels
from .policies import FrequencyTracker, PolicyConfig, load_config
from .provenance import GENESIS, chain, link, provenance
from .schema import Call, SchemaError, parse_call

CHUNK = 256


@dataclass
class IngestReport:
    calls: list[Call] = field(default_factory=list)
    quarantined: list[dict] = field(default_factory=list)
    exact_duplicates: int = 0
    lines_in: int = 0


def ingest(lines: Iterable[str]) -> IngestReport:
    rep = IngestReport()
    seen: dict[str, str] = {}
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        rep.lines_in += 1
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            rep.quarantined.append({"line": line_no, "call_id": None, "reason": f"invalid JSON: {exc.msg}"})
            continue
        try:
            call = parse_call(raw)
        except SchemaError as exc:
            cid = raw.get("call_id") if isinstance(raw, dict) else None
            rep.quarantined.append({"line": line_no, "call_id": cid if isinstance(cid, str) else None,
                                    "reason": str(exc)})
            continue
        prev = seen.get(call.call_id)
        if prev is not None:
            if prev == call.content_hash:
                rep.exact_duplicates += 1            # idempotent re-delivery
            else:
                rep.quarantined.append({"line": line_no, "call_id": call.call_id,
                                        "reason": "conflicting duplicate: same call_id, different content"})
            continue
        seen[call.call_id] = call.content_hash
        rep.calls.append(call)
    return rep


# --------------------------------------------------------------------------- #
# Parallel workers
# --------------------------------------------------------------------------- #
_W_MODELS: PerceptionModels | None = None
_W_CFG: PolicyConfig | None = None


def _init_worker(model_path: str, cfg_path: str | None) -> None:
    global _W_MODELS, _W_CFG
    _W_MODELS = PerceptionModels.load(model_path)
    _W_CFG = load_config(cfg_path)


def _work(chunk: list[Call]) -> list[AuditResult]:
    assert _W_MODELS is not None and _W_CFG is not None
    return audit_calls(chunk, _W_MODELS, _W_CFG)


def _chunks(items: list, n: int) -> Iterator[list]:
    for i in range(0, len(items), n):
        yield items[i:i + n]


def audit_all(calls: list[Call], model_path: str, cfg: PolicyConfig, cfg_path: str | None = None,
              workers: int = 1, models: PerceptionModels | None = None) -> list[AuditResult]:
    calls = sorted(calls, key=lambda c: c.call_id)          # order-independent output
    if workers <= 1 or len(calls) < 2 * CHUNK:
        models = models or PerceptionModels.load(model_path)
        results = []
        for ch in _chunks(calls, CHUNK):
            results.extend(audit_calls(ch, models, cfg))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(str(model_path), cfg_path)) as ex:
            results = [r for part in ex.map(_work, list(_chunks(calls, CHUNK))) for r in part]

    # Cross-call policy, in chronological order (ties broken by call_id).
    tracker = FrequencyTracker(cfg)
    for r in sorted(results, key=lambda r: (r.call.started_at, r.call.call_id)):
        f = tracker.observe(r.call)
        if f is not None:
            r.add(f)
    return results


# --------------------------------------------------------------------------- #
# File-level entry point
# --------------------------------------------------------------------------- #
def run_audit(input_path: str | Path, out_dir: str | Path, model_path: str | Path,
              cfg_path: str | None = None, workers: int | None = None) -> dict:
    cfg = load_config(cfg_path)
    workers = workers or max(1, (os.cpu_count() or 1))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    with open(input_path, encoding="utf-8") as fh:
        rep = ingest(fh)
    t1 = time.perf_counter()
    results = audit_all(rep.calls, str(model_path), cfg, cfg_path, workers)
    t2 = time.perf_counter()

    # Conservation invariant, checked at runtime as well as in tests.
    accounted = len(results) + len(rep.quarantined) + rep.exact_duplicates
    if accounted != rep.lines_in:
        raise RuntimeError(f"conservation violated: {rep.lines_in} in, {accounted} accounted")

    prov = provenance(PerceptionModels.load(model_path), cfg_path)
    rows = [{**r.as_dict(), "provenance": prov} for r in sorted(results, key=lambda r: r.call.call_id)]
    rows, head = chain(rows)                    # tamper-evident hash chain
    with (out / "audits.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    with (out / "quarantine.jsonl").open("w", encoding="utf-8") as f:
        for q in rep.quarantined:
            f.write(json.dumps(q, ensure_ascii=False, sort_keys=True) + "\n")

    counts = {v: 0 for v in ("PASS", "REVIEW", "VIOLATION", "CRITICAL")}
    for row in rows:
        counts[row["verdict"]] += 1
    return {
        "lines_in": rep.lines_in, "audited": len(results), "quarantined": len(rep.quarantined),
        "exact_duplicates": rep.exact_duplicates, "verdicts": counts, "workers": workers,
        "provenance": prov, "log_head_hash": head,
        "ingest_seconds": round(t1 - t0, 3), "audit_seconds": round(t2 - t1, 3),
        "calls_per_second": round(len(results) / max(t2 - t1, 1e-9), 1),
    }


def stream(model_path: str | Path, cfg_path: str | None = None,
           src=sys.stdin, dst=sys.stdout) -> None:
    """Continuous mode: one JSON call per input line -> one audit JSON per output line.

    Note: P03 (frequency) assumes calls arrive roughly in start-time order; a
    production deployment would key the tracker by customer in a shared store.
    """
    cfg = load_config(cfg_path)
    models = PerceptionModels.load(model_path)
    tracker = FrequencyTracker(cfg)
    prov = provenance(models, cfg_path)
    prev = GENESIS
    seen: dict[str, str] = {}
    for line in src:
        if not line.strip():
            continue
        rep = ingest([line])
        if rep.quarantined:
            dst.write(json.dumps({"quarantined": rep.quarantined[0]}) + "\n")
            dst.flush()
            continue
        call = rep.calls[0]
        if call.call_id in seen:
            status = "duplicate" if seen[call.call_id] == call.content_hash else "conflicting_duplicate"
            dst.write(json.dumps({"call_id": call.call_id, "skipped": status}) + "\n")
            dst.flush()
            continue
        seen[call.call_id] = call.content_hash
        res = audit_calls([call], models, cfg)[0]
        f = tracker.observe(call)
        if f is not None:
            res.add(f)
        rec = link({**res.as_dict(), "provenance": prov}, prev)
        prev = rec["chain"]["hash"]
        dst.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        dst.flush()
