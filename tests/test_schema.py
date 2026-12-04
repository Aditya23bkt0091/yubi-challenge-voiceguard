"""Input contract: anything malformed is rejected with a reason (then quarantined)."""
import pytest

from conftest import make_raw
from voiceguard.schema import SchemaError, canonical_hash, parse_call


def test_valid_call_parses():
    call = parse_call(make_raw())
    assert call.call_id == "C-1"
    assert len(call.turns) == 6
    assert call.local_start().hour == 11
    assert call.account.approved_amounts() == (12500.0, 37500.0)


def test_hash_is_independent_of_key_order():
    raw = make_raw()
    reordered = dict(reversed(list(raw.items())))
    assert canonical_hash(raw) == canonical_hash(reordered)


@pytest.mark.parametrize("field", ["call_id", "agent_id", "campaign", "started_at", "customer_tz",
                                   "dnc_listed", "account", "turns"])
def test_missing_required_field(field):
    raw = make_raw()
    del raw[field]
    with pytest.raises(SchemaError, match=field):
        parse_call(raw)


@pytest.mark.parametrize("overrides,msg", [
    ({"started_at": "2026-11-10T11:00:00"}, "UTC offset"),
    ({"started_at": "yesterday"}, "ISO-8601"),
    ({"customer_tz": "Mars/Olympus"}, "timezone"),
    ({"campaign": "telesales"}, "campaign"),
    ({"turns": []}, "no turns"),
    ({"dnc_listed": "no"}, "dnc_listed"),
    ({"account": {"emi_amount": True}}, "bool"),
    ({"account": {"emi_amount": -5}}, "non-negative"),
    ({"account": {"due_date": "05-11-2026"}}, "YYYY-MM-DD"),
])
def test_bad_values_rejected(overrides, msg):
    with pytest.raises(SchemaError, match=msg):
        parse_call(make_raw(**overrides))


def test_turn_level_validation():
    bad_speaker = make_raw(turns=[{"speaker": "bot", "text": "hi", "t_start": 0}])
    with pytest.raises(SchemaError, match="speaker"):
        parse_call(bad_speaker)
    backwards = make_raw(turns=[{"speaker": "agent", "text": "a", "t_start": 5},
                                {"speaker": "customer", "text": "b", "t_start": 1}])
    with pytest.raises(SchemaError, match="backwards"):
        parse_call(backwards)
    bad_conf = make_raw(turns=[{"speaker": "agent", "text": "a", "t_start": 0, "asr_confidence": 1.7}])
    with pytest.raises(SchemaError, match="asr_confidence"):
        parse_call(bad_conf)


def test_non_object_record():
    with pytest.raises(SchemaError):
        parse_call(["not", "a", "dict"])
