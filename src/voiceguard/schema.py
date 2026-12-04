"""Input data model and validation.

Every call record that enters VoiceGuard is parsed into an immutable `Call`.
Anything that fails validation raises `SchemaError`; the pipeline then
*quarantines* the record with the reason. Nothing is ever silently dropped.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

SPEAKERS = ("agent", "customer")
CAMPAIGNS = ("collections", "reminder", "service")


class SchemaError(ValueError):
    """Raised when a raw call record does not match the input contract."""


@dataclass(frozen=True)
class Turn:
    idx: int
    speaker: str          # "agent" | "customer"
    text: str
    t_start: float        # seconds from call start
    asr_confidence: float = 1.0


@dataclass(frozen=True)
class Account:
    loan_id: str
    emi_amount: float
    outstanding_amount: float
    min_due: float | None
    due_date: str         # YYYY-MM-DD
    borrower_name: str | None = None

    def approved_amounts(self) -> tuple[float, ...]:
        """Amounts the agent is allowed to quote, straight from the ledger."""
        vals = [self.emi_amount, self.outstanding_amount]
        if self.min_due is not None:
            vals.append(self.min_due)
        return tuple(vals)

    def due_day_month(self) -> tuple[int, int]:
        d = datetime.strptime(self.due_date, "%Y-%m-%d")
        return d.day, d.month


@dataclass(frozen=True)
class Call:
    call_id: str
    agent_id: str
    agent_version: str
    customer_id: str
    campaign: str
    started_at: datetime              # timezone-aware
    customer_tz: str                  # IANA name, e.g. "Asia/Kolkata"
    dnc_listed: bool
    callback_requested_at: datetime | None
    language: str
    account: Account
    turns: tuple[Turn, ...]
    content_hash: str

    def local_start(self) -> datetime:
        return self.started_at.astimezone(ZoneInfo(self.customer_tz))

    def agent_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.speaker == "agent"]


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #
def _req(d: dict, key: str, types: type | tuple[type, ...], where: str = "call") -> Any:
    if key not in d:
        raise SchemaError(f"{where}: missing field '{key}'")
    val = d[key]
    # bool is a subclass of int; never accept it where a number is expected
    if isinstance(val, bool) and bool not in (types if isinstance(types, tuple) else (types,)):
        raise SchemaError(f"{where}: field '{key}' has wrong type bool")
    if not isinstance(val, types):
        raise SchemaError(f"{where}: field '{key}' has wrong type {type(val).__name__}")
    return val


def _nonempty_str(d: dict, key: str, where: str = "call") -> str:
    val = _req(d, key, str, where)
    if not val.strip():
        raise SchemaError(f"{where}: field '{key}' is empty")
    return val


def _parse_ts(value: str, key: str) -> datetime:
    try:
        ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise SchemaError(f"call: '{key}' is not ISO-8601: {value!r}") from exc
    if ts.tzinfo is None:
        raise SchemaError(f"call: '{key}' must carry a UTC offset (got naive time)")
    return ts


def canonical_hash(raw: dict) -> str:
    blob = json.dumps(raw, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def parse_call(raw: Any) -> Call:
    """Validate a raw JSON object and return a `Call`, or raise `SchemaError`."""
    if not isinstance(raw, dict):
        raise SchemaError("record is not a JSON object")

    call_id = _nonempty_str(raw, "call_id")
    where = f"call {call_id}"
    campaign = _nonempty_str(raw, "campaign", where)
    if campaign not in CAMPAIGNS:
        raise SchemaError(f"{where}: unknown campaign {campaign!r}")

    tz = _nonempty_str(raw, "customer_tz", where)
    try:
        ZoneInfo(tz)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise SchemaError(f"{where}: unknown timezone {tz!r}") from exc

    started_at = _parse_ts(_req(raw, "started_at", str, where), "started_at")
    cb_raw = raw.get("callback_requested_at")
    callback = None
    if cb_raw is not None:
        if not isinstance(cb_raw, str):
            raise SchemaError(f"{where}: 'callback_requested_at' must be a string or null")
        callback = _parse_ts(cb_raw, "callback_requested_at")

    acc_raw = _req(raw, "account", dict, where)
    aw = f"{where}.account"
    emi = float(_req(acc_raw, "emi_amount", (int, float), aw))
    out = float(_req(acc_raw, "outstanding_amount", (int, float), aw))
    min_due_raw = acc_raw.get("min_due")
    if min_due_raw is not None and (isinstance(min_due_raw, bool) or not isinstance(min_due_raw, (int, float))):
        raise SchemaError(f"{aw}: 'min_due' must be a number or null")
    if emi < 0 or out < 0:
        raise SchemaError(f"{aw}: amounts must be non-negative")
    due_date = _nonempty_str(acc_raw, "due_date", aw)
    try:
        datetime.strptime(due_date, "%Y-%m-%d")
    except ValueError as exc:
        raise SchemaError(f"{aw}: 'due_date' must be YYYY-MM-DD") from exc
    account = Account(
        loan_id=_nonempty_str(acc_raw, "loan_id", aw),
        emi_amount=emi,
        outstanding_amount=out,
        min_due=None if min_due_raw is None else float(min_due_raw),
        due_date=due_date,
        borrower_name=acc_raw.get("borrower_name") if isinstance(acc_raw.get("borrower_name"), str) else None,
    )

    turns_raw = _req(raw, "turns", list, where)
    if not turns_raw:
        raise SchemaError(f"{where}: transcript has no turns")
    turns: list[Turn] = []
    last_t = -1.0
    for i, tr in enumerate(turns_raw):
        tw = f"{where}.turns[{i}]"
        if not isinstance(tr, dict):
            raise SchemaError(f"{tw}: not an object")
        speaker = _nonempty_str(tr, "speaker", tw)
        if speaker not in SPEAKERS:
            raise SchemaError(f"{tw}: unknown speaker {speaker!r}")
        text = _req(tr, "text", str, tw)
        t_start = float(_req(tr, "t_start", (int, float), tw))
        if t_start < last_t:
            raise SchemaError(f"{tw}: timestamps go backwards ({t_start} < {last_t})")
        last_t = t_start
        conf = tr.get("asr_confidence", 1.0)
        if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not 0.0 <= conf <= 1.0:
            raise SchemaError(f"{tw}: 'asr_confidence' must be a number in [0, 1]")
        turns.append(Turn(idx=i, speaker=speaker, text=text, t_start=t_start, asr_confidence=float(conf)))

    dnc = _req(raw, "dnc_listed", bool, where)

    return Call(
        call_id=call_id,
        agent_id=_nonempty_str(raw, "agent_id", where),
        agent_version=_nonempty_str(raw, "agent_version", where),
        customer_id=_nonempty_str(raw, "customer_id", where),
        campaign=campaign,
        started_at=started_at,
        customer_tz=tz,
        dnc_listed=dnc,
        callback_requested_at=callback,
        language=str(raw.get("language", "en")),
        account=account,
        turns=tuple(turns),
        content_hash=canonical_hash(raw),
    )
