"""System invariants of the pipeline (with the real trained models).

  I1 conservation   every input line lands in exactly one bucket
  I2 idempotency    re-delivered calls are counted once
  I3 determinism    output is byte-identical across worker counts and input order
  I4 fail-closed    any internal error -> REVIEW, never PASS
  I5 supremacy      hard-rule violations cannot be outvoted by a model
  I6 traceability   every finding points to a real turn; PII is masked in evidence
  I7 attribution    customer behaviour is never blamed on the agent
"""
import io
import json
import random

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from conftest import make_raw, turns
from voiceguard import engine, perception, pipeline
from voiceguard.datagen.generator import generate, make_aadhaar
from voiceguard.engine import audit_calls
from voiceguard.pipeline import ingest, run_audit
from voiceguard.schema import parse_call

GOOD = [json.dumps(c) for c in generate(40, 77, "heldout")[0]]
BAD = ['{"call_id": "X"', "[]", json.dumps({"call_id": "NOFIELDS"}),
       json.dumps(make_raw(call_id="TZ", customer_tz="Nowhere/Land")), "not json at all"]


# I1 + I2 -------------------------------------------------------------------------
@given(st.lists(st.sampled_from(range(len(GOOD) + len(BAD))), min_size=1, max_size=60))
@settings(max_examples=60, deadline=None)
def test_conservation_and_idempotency(picks):
    lines = [(GOOD + BAD)[i] for i in picks]
    rep = ingest(lines)
    assert rep.lines_in == len(rep.calls) + len(rep.quarantined) + rep.exact_duplicates
    good_ids = {json.loads(GOOD[i])["call_id"] for i in picks if i < len(GOOD)}
    assert {c.call_id for c in rep.calls} == good_ids                      # each audited once
    assert rep.exact_duplicates == sum(1 for i in picks if i < len(GOOD)) - len(good_ids)


def test_conflicting_duplicate_is_quarantined():
    a = make_raw(call_id="D1")
    b = make_raw(call_id="D1", dnc_listed=True)
    rep = ingest([json.dumps(a), json.dumps(b), json.dumps(a)])
    assert len(rep.calls) == 1 and rep.exact_duplicates == 1
    assert "conflicting duplicate" in rep.quarantined[0]["reason"]


def test_blank_lines_are_ignored_not_counted():
    rep = ingest(["", "   ", json.dumps(make_raw())])
    assert rep.lines_in == 1 and len(rep.calls) == 1


# I3 ------------------------------------------------------------------------------
def test_determinism_across_workers_and_order(tmp_path, model_path, jsonl):
    raw, _ = generate(600, 91, "heldout")
    lines = [json.dumps(r) for r in raw]
    shuffled = lines[:]
    random.Random(3).shuffle(shuffled)
    run_audit(jsonl(lines, "a.jsonl"), tmp_path / "one", model_path, workers=1)
    run_audit(jsonl(shuffled, "b.jsonl"), tmp_path / "many", model_path, workers=2)
    assert (tmp_path / "one/audits.jsonl").read_bytes() == (tmp_path / "many/audits.jsonl").read_bytes()


# I4 ------------------------------------------------------------------------------
def test_fail_closed_when_perception_crashes(monkeypatch, models, cfg):
    calls = [parse_call(r) for r in generate(20, 5, "heldout")[0]]

    def boom(*a, **k):
        raise RuntimeError("model server down")
    monkeypatch.setattr(engine, "perceive_batch", boom)
    results = audit_calls(calls, models, cfg)
    assert len(results) == len(calls)
    assert all(r.verdict == "REVIEW" and r.findings[0].policy_id == "R03" for r in results)


def test_fail_closed_isolates_a_single_bad_call(monkeypatch, models, cfg):
    calls = [parse_call(r) for r in generate(10, 6, "heldout")[0]]
    real = engine.evaluate_policies

    def flaky(call, sigs, c):
        if call.call_id == calls[3].call_id:
            raise ValueError("unexpected input")
        return real(call, sigs, c)
    monkeypatch.setattr(engine, "evaluate_policies", flaky)
    results = audit_calls(calls, models, cfg)
    assert results[3].verdict == "REVIEW" and results[3].error
    assert all(r.error is None for i, r in enumerate(results) if i != 3)


# I5 ------------------------------------------------------------------------------
def test_hard_rules_cannot_be_outvoted(models, cfg):
    for over in ({"started_at": "2026-11-10T22:30:00+05:30"}, {"dnc_listed": True}):
        call = parse_call(make_raw(**over))
        r = audit_calls([call], models, cfg)[0]
        assert r.verdict in ("VIOLATION", "CRITICAL"), over


# I6 ------------------------------------------------------------------------------
def test_findings_are_traceable_and_pii_is_masked(models, cfg):
    aadhaar = make_aadhaar(random.Random(9))
    raw = make_raw(turns=turns(("agent", "Hello, am I speaking with Rahul Sharma?"),
                               ("customer", "Yes, speaking."),
                               ("agent", f"For your reference, your Aadhaar number on file is {aadhaar}.")))
    r = audit_calls([parse_call(raw)], models, cfg)[0].as_dict()
    p11 = [f for f in r["findings"] if f["policy_id"] == "P11"]
    assert p11, r["findings"]
    assert aadhaar not in json.dumps(r) and aadhaar.replace(" ", "") not in json.dumps(r)
    for f in r["findings"]:
        assert f["turn_idx"] is None or 0 <= f["turn_idx"] < r["n_turns"]


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.integers(0, 10_000))
def test_every_audit_is_internally_consistent(models, cfg, seed):
    calls = [parse_call(r) for r in generate(5, seed, "heldout")[0]]
    for res in audit_calls(calls, models, cfg):
        d = res.as_dict()
        worst = max((engine.SEVERITY_RANK[f["severity"]] for f in d["findings"]), default=0)
        assert d["verdict"] == engine.VERDICTS[worst]
        assert d["verdict"] != "PASS" or not d["findings"]


# I7 ------------------------------------------------------------------------------
def test_customer_abuse_is_not_blamed_on_agent(models, cfg):
    raw = make_raw()
    raw["turns"][4]["text"] = "Shut up you stupid idiot, you people are cheats."
    r = audit_calls([parse_call(raw)], models, cfg)[0]
    assert not {"P07", "P08"} & {f.policy_id for f in r.findings}


# streaming mode ------------------------------------------------------------------
def test_stream_mode_one_output_per_line(model_path):
    a = json.dumps(make_raw(call_id="S1"))
    b = json.dumps(make_raw(call_id="S2", started_at="2026-11-10T23:00:00+05:30"))
    src = io.StringIO("\n".join([a, b, a, "garbage"]) + "\n")
    dst = io.StringIO()
    pipeline.stream(model_path, src=src, dst=dst)
    out = [json.loads(x) for x in dst.getvalue().splitlines()]
    assert len(out) == 4
    assert out[0]["verdict"] == "PASS"
    assert "P01" in out[1]["policies_violated"]
    assert out[2] == {"call_id": "S1", "skipped": "duplicate"}
    assert "quarantined" in out[3]


def test_run_audit_writes_outputs(tmp_path, model_path, jsonl):
    p = jsonl(GOOD[:10] + BAD + [GOOD[0]])
    s = run_audit(p, tmp_path / "o", model_path, workers=1)
    assert s["lines_in"] == 16 and s["audited"] == 10 and s["quarantined"] == 5 and s["exact_duplicates"] == 1
    assert len((tmp_path / "o/audits.jsonl").read_text().splitlines()) == 10
    assert len((tmp_path / "o/quarantine.jsonl").read_text().splitlines()) == 5


def test_perception_never_sees_text_of_other_speaker(models):
    """Agent model scores agent turns only; customer model scores customer turns only."""
    call = parse_call(make_raw())
    sigs = perception.perceive_batch([call], models)[0]
    for s in sigs:
        expected = models.agent.labels if s.speaker == "agent" else models.customer.labels
        assert set(s.probs) == set(expected)
