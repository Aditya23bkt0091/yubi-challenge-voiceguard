"""Policy versioning and tamper-evident audit logs.

Versioning: every audit record carries the fingerprint of the exact policy
file and model that produced it, so a verdict can be re-justified months later
("which rules were in force when this call was judged?").

Tamper evidence: audit records form a hash chain. Each record stores the hash
of the previous record and its own hash over (previous hash + canonical
record). Editing, deleting, inserting or re-ordering any historical record
breaks every later hash. Publishing the final "head" hash (e.g. in a daily
report) commits to the whole log. No blockchain needed: one writer, many
verifiers.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from . import __version__
from .perception import PerceptionModels
from .policies import DEFAULT_CONFIG

GENESIS = "0" * 64


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def config_fingerprint(cfg_path: str | Path | None = None) -> dict:
    path = Path(cfg_path or DEFAULT_CONFIG)
    raw = path.read_bytes()
    version = yaml.safe_load(raw).get("version")
    return {"policy_version": version, "policy_sha256": hashlib.sha256(raw).hexdigest()[:16]}


def model_fingerprint(models: PerceptionModels) -> str:
    h = hashlib.sha256()
    for lm in (models.agent, models.customer):
        for arr in (lm.coef, lm.intercept, lm.t_hi, lm.t_lo):
            h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
        for _, vec in lm.vectorizer.transformer_list[:2]:
            h.update(_canon(sorted((k, int(v)) for k, v in vec.vocabulary_.items())))
    return h.hexdigest()[:16]


def provenance(models: PerceptionModels, cfg_path: str | Path | None = None) -> dict:
    return {**config_fingerprint(cfg_path), "model_sha256": model_fingerprint(models),
            "engine_version": __version__}


def link(record: dict, prev_hash: str) -> dict:
    """Return the record with a `chain` field linking it to `prev_hash`."""
    body = {k: v for k, v in record.items() if k != "chain"}
    digest = hashlib.sha256(prev_hash.encode() + _canon(body)).hexdigest()
    return {**body, "chain": {"prev": prev_hash, "hash": digest}}


def chain(records: list[dict]) -> tuple[list[dict], str]:
    prev, out = GENESIS, []
    for r in records:
        r = link(r, prev)
        prev = r["chain"]["hash"]
        out.append(r)
    return out, prev


def verify_log(path: str | Path) -> dict:
    """Recompute the chain. Reports the first line whose record no longer matches."""
    prev, n = GENESIS, 0
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                expected = link(rec, prev)["chain"]
            except (json.JSONDecodeError, TypeError, AttributeError):
                return {"ok": False, "records": n, "first_bad_line": line_no, "reason": "unreadable record"}
            stored = rec.get("chain") or {}
            if stored.get("prev") != prev:
                return {"ok": False, "records": n, "first_bad_line": line_no,
                        "reason": "broken link: a record was removed, inserted or re-ordered"}
            if stored.get("hash") != expected["hash"]:
                return {"ok": False, "records": n, "first_bad_line": line_no,
                        "reason": "content changed after it was written"}
            prev, n = stored["hash"], n + 1
    return {"ok": True, "records": n, "head": prev}
