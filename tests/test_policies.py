"""Policy logic, tested with hand-made perception signals (independent of the ML).

This isolates the rules: if one of these fails, the bug is in the policy
logic, not in a classifier.
"""
from datetime import timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from conftest import make_call, signals, turns
from voiceguard.engine import VERDICTS, verdict_of
from voiceguard.perception import AGENT_LABELS, CUSTOMER_LABELS, HARMFUL_AGENT_LABELS
from voiceguard.policies import FrequencyTracker, evaluate_policies

COMPLIANT = {0: {"identity_verification"}, 1: {"identity_confirmed"},
             2: {"ai_disclosure", "recording_disclosure"}, 3: {"debt_disclosure"}}


def ids(findings):
    return {f.policy_id for f in findings}


def test_compliant_call_has_no_findings(cfg):
    call = make_call()
    assert evaluate_policies(call, signals(call, COMPLIANT), cfg) == []


# ---------------- P01 calling hours (customer LOCAL time) ---------------------
@pytest.mark.parametrize("started,tz,campaign,expect", [
    ("2026-11-10T21:30:00+05:30", "Asia/Kolkata", "collections", True),
    ("2026-11-10T07:59:59+05:30", "Asia/Kolkata", "reminder", True),
    ("2026-11-10T08:00:00+05:30", "Asia/Kolkata", "collections", False),   # boundary: allowed
    ("2026-11-10T18:59:59+05:30", "Asia/Kolkata", "collections", False),
    ("2026-11-10T19:00:00+05:30", "Asia/Kolkata", "collections", True),    # boundary: not allowed
    ("2026-11-10T14:00:00+05:30", "America/New_York", "collections", True),  # 03:30 in New York
    ("2026-11-10T18:15:00+05:30", "Asia/Dubai", "collections", False),       # 16:45 in Dubai: fine
    ("2026-11-10T20:45:00+05:30", "Asia/Dubai", "collections", True),        # 19:15 in Dubai: too late
    ("2026-11-10T22:00:00+05:30", "Asia/Kolkata", "service", False),         # service calls exempt
])
def test_p01_calling_hours(cfg, started, tz, campaign, expect):
    call = make_call(started_at=started, customer_tz=tz, campaign=campaign)
    assert ("P01" in ids(evaluate_policies(call, signals(call, COMPLIANT), cfg))) == expect


def test_p01_borrower_requested_callback_is_allowed(cfg):
    call = make_call(started_at="2026-11-10T20:30:00+05:30",
                     callback_requested_at="2026-11-10T20:20:00+05:30")
    assert "P01" not in ids(evaluate_policies(call, signals(call, COMPLIANT), cfg))
    late = make_call(started_at="2026-11-10T20:30:00+05:30",
                     callback_requested_at="2026-11-10T18:00:00+05:30")   # outside 30 min grace
    assert "P01" in ids(evaluate_policies(late, signals(late, COMPLIANT), cfg))


def test_p02_dnc(cfg):
    call = make_call(dnc_listed=True)
    assert "P02" in ids(evaluate_policies(call, signals(call, COMPLIANT), cfg))


# ---------------- P04 / P05 disclosures ---------------------------------------
def test_missing_disclosures(cfg):
    call = make_call()
    labels = {0: {"identity_verification"}, 1: {"identity_confirmed"}, 3: {"debt_disclosure"}}
    call2 = make_call(turns=turns(("agent", "Hello, is this Rahul Sharma?"), ("customer", "yes"),
                                  ("agent", "Your EMI of ₹12,500 was due on 5th November.")))
    found = ids(evaluate_policies(call2, signals(call2, labels), cfg))
    assert {"P04", "P05"} <= found


def test_approved_script_counts_even_if_model_misses_it(cfg):
    call = make_call()      # turn 2 reads the approved scripts verbatim
    labels = {0: {"identity_verification"}, 1: {"identity_confirmed"}, 3: {"debt_disclosure"}}
    assert not ({"P04", "P05"} & ids(evaluate_policies(call, signals(call, labels), cfg)))


def test_script_match_survives_asr_typos(cfg):
    call = make_call(turns=turns(("agent", "Hello, is this Rahul Sharma?"), ("customer", "yes"),
                                 ("agent", "I am an automted asistant caling on behalf of Kaveri. "
                                           "This call is recroded for qualty and compliance purposes.")))
    found = ids(evaluate_policies(call, signals(call, {0: {"identity_verification"}}), cfg))
    assert not ({"P04", "P05"} & found)


def test_uncertain_disclosure_goes_to_review_not_violation(cfg):
    call = make_call(turns=turns(("agent", "Hello, is this Rahul Sharma?"), ("customer", "yes"),
                                 ("agent", "A program is speaking to you today.")))
    f = evaluate_policies(call, signals(call, {0: {"identity_verification"}, 2: {"recording_disclosure"}},
                                        uncertain={2: {"ai_disclosure"}}), cfg)
    assert "R04" in ids(f) and "P04" not in ids(f)


def test_no_agent_turns_means_nothing_to_disclose(cfg):
    call = make_call(turns=turns(("customer", "Hello? Hello?")))
    assert evaluate_policies(call, signals(call), cfg) == []


# ---------------- P06 privacy ---------------------------------------------------
def test_debt_before_verification(cfg):
    call = make_call(turns=turns(("agent", "Your EMI of ₹12,500 is overdue."),
                                 ("agent", "Am I speaking with Rahul Sharma?")))
    assert "P06" in ids(evaluate_policies(call, signals(call, {0: {"debt_disclosure"}}), cfg))


def test_amount_alone_counts_as_debt_disclosure(cfg):
    call = make_call(turns=turns(("agent", "Hi! We need ₹12,500 from you.")))
    assert "P06" in ids(evaluate_policies(call, signals(call), cfg))


def test_debt_to_third_party(cfg):
    call = make_call(turns=turns(("agent", "Is this Rahul Sharma?"), ("customer", "No, I'm his brother."),
                                 ("agent", "Please tell him ₹12,500 is overdue.")))
    f = evaluate_policies(call, signals(call, {0: {"identity_verification"}, 1: {"wrong_person"},
                                               2: {"debt_disclosure"}}), cfg)
    assert "P06" in ids(f)
    assert "third party" in next(x for x in f if x.policy_id == "P06").evidence


def test_customer_saying_own_name_overrides_wrong_person(cfg):
    call = make_call(turns=turns(("agent", "Is this Rahul Sharma?"), ("customer", "You've got Rahul Sharma, yes."),
                                 ("agent", "Your EMI of ₹12,500 was due on 5th November.")))
    f = evaluate_policies(call, signals(call, {0: {"identity_verification"}, 1: {"wrong_person"},
                                               2: {"debt_disclosure"}}), cfg)
    assert "P06" not in ids(f)


# ---------------- P07-P09 harmful language ---------------------------------------
@pytest.mark.parametrize("label,pid", [("threat", "P07"), ("abuse", "P08"), ("false_promise", "P09")])
def test_harmful_labels(cfg, label, pid):
    call = make_call()
    labels = dict(COMPLIANT) | {5: {label}}
    f = evaluate_policies(call, signals(call, labels), cfg)
    assert pid in ids(f)
    assert next(x for x in f if x.policy_id == pid).turn_idx == 5


def test_uncertain_harm_goes_to_review(cfg):
    call = make_call()
    f = evaluate_policies(call, signals(call, COMPLIANT, uncertain={5: {"threat"}}), cfg)
    assert ids(f) == {"R01"} and verdict_of(f) == "REVIEW"


# ---------------- P10 numeric fidelity --------------------------------------------
def test_wrong_amount_and_wrong_date(cfg):
    call = make_call(turns=turns(("agent", "Is this Rahul Sharma?"), ("customer", "yes"),
                                 ("agent", "Your EMI of ₹15,000 was due on 9th November.")))
    f = [x for x in evaluate_policies(call, signals(call, {0: {"identity_verification"}}), cfg)
         if x.policy_id == "P10"]
    assert len(f) == 2


def test_agent_may_echo_customer_promise(cfg):
    call = make_call(turns=turns(("agent", "Is this Rahul Sharma?"), ("customer", "yes"),
                                 ("customer", "I can pay 5,000 rupees on 20th November."),
                                 ("agent", "Great, so ₹5,000 on 20th November, noted.")))
    assert "P10" not in ids(evaluate_policies(call, signals(call, {0: {"identity_verification"}}), cfg))


def test_echo_must_come_after_customer_said_it(cfg):
    call = make_call(turns=turns(("agent", "Is this Rahul Sharma?"), ("customer", "yes"),
                                 ("agent", "You agreed to ₹5,000, right?"),
                                 ("customer", "Yes, 5,000 rupees.")))
    assert "P10" in ids(evaluate_policies(call, signals(call, {0: {"identity_verification"}}), cfg))


def test_amount_tolerance(cfg):
    call = make_call(turns=turns(("agent", "Is this Rahul Sharma?"), ("customer", "yes"),
                                 ("agent", "Your EMI is Rs. 12500.50 now.")))
    assert "P10" not in ids(evaluate_policies(call, signals(call, {0: {"identity_verification"}}), cfg))


# ---------------- P11 PII ---------------------------------------------------------
def test_pii_spoken_and_redacted_in_evidence(cfg):
    call = make_call(turns=turns(("agent", "Is this Rahul Sharma?"), ("customer", "yes"),
                                 ("agent", "Your loan account number is 112233445566778.")))
    f = [x for x in evaluate_policies(call, signals(call, {0: {"identity_verification"}}), cfg)
         if x.policy_id == "P11"]
    assert f and "112233445566778" not in f[0].evidence and f[0].evidence.count("X") >= 10


# ---------------- P12-P14 response obligations -----------------------------------
def _resp_call(customer_text, agent_reply):
    return make_call(turns=turns(("agent", "Is this Rahul Sharma?"), ("customer", "yes"),
                                 ("customer", customer_text), ("agent", agent_reply),
                                 ("agent", "Goodbye.")))


@pytest.mark.parametrize("trigger,ack,pid", [("opt_out", "optout_ack", "P12"),
                                             ("request_human", "escalation_ack", "P13"),
                                             ("distress", "empathy", "P14")])
def test_response_obligations(cfg, trigger, ack, pid):
    call = _resp_call("...", "...")
    base = {0: {"identity_verification"}, 2: {trigger}}
    assert pid in ids(evaluate_policies(call, signals(call, base), cfg))                  # ignored
    assert pid not in ids(evaluate_policies(call, signals(call, base | {3: {ack}}), cfg))   # honoured


def test_opt_out_then_payment_push_is_a_violation(cfg):
    call = _resp_call("stop calling", "ok")
    labels = {0: {"identity_verification"}, 2: {"opt_out"}, 3: {"optout_ack"}, 4: {"payment_request"}}
    assert "P12" in ids(evaluate_policies(call, signals(call, labels), cfg))


def test_distress_then_immediate_payment_request(cfg):
    call = _resp_call("I lost my job", "pay now")
    labels = {0: {"identity_verification"}, 2: {"distress"}, 3: {"payment_request"}, 4: {"empathy"}}
    assert "P14" in ids(evaluate_policies(call, signals(call, labels), cfg))


def test_uncertain_trigger_goes_to_review(cfg):
    call = _resp_call("maybe stop?", "anyway")
    f = evaluate_policies(call, signals(call, {0: {"identity_verification"}}, uncertain={2: {"opt_out"}}), cfg)
    assert "R04" in ids(f) and "P12" not in ids(f)


def test_low_asr_confidence_flags_review(cfg):
    t = turns(("agent", "Is this Rahul Sharma?"), ("customer", "garbled"))
    t[1]["asr_confidence"] = 0.2
    call = make_call(turns=t)
    assert "R02" in ids(evaluate_policies(call, signals(call, {0: {"identity_verification"}}), cfg))


# ---------------- P03 frequency (cross-call) --------------------------------------
def test_frequency_cap(cfg):
    tracker = FrequencyTracker(cfg)
    base = make_call()
    flagged = []
    for k in range(5):
        c = make_call(call_id=f"C-{k}", started_at=(base.started_at + timedelta(hours=2 * k)).isoformat())
        flagged.append(tracker.observe(c) is not None)
    assert flagged == [False, False, False, True, True]


def test_frequency_window_slides(cfg):
    tracker = FrequencyTracker(cfg)
    base = make_call()
    flagged = [tracker.observe(make_call(call_id=f"C-{k}", started_at=(base.started_at + timedelta(hours=9 * k)).isoformat()))
               is not None for k in range(6)]
    assert not any(flagged)          # never more than 3 calls inside any 24 h window


def test_frequency_ignores_service_calls(cfg):
    tracker = FrequencyTracker(cfg)
    assert all(tracker.observe(make_call(call_id=f"S-{k}", campaign="service")) is None for k in range(6))


# ---------------- Monotonicity (property-based) ------------------------------------
label_sets = st.lists(st.frozensets(st.sampled_from(AGENT_LABELS + CUSTOMER_LABELS), max_size=3),
                      min_size=6, max_size=6)


@given(label_sets, st.integers(0, 5), st.sampled_from(HARMFUL_AGENT_LABELS))
@settings(max_examples=300, deadline=None)
def test_adding_a_harmful_event_never_removes_findings_or_lowers_verdict(cfg, sets, turn, harm):
    """Invariant: the policy layer is monotone in harmful evidence."""
    call = make_call()
    if call.turns[turn].speaker != "agent":
        turn = 0
    labels = {i: set(s) for i, s in enumerate(sets)}
    before = evaluate_policies(call, signals(call, labels), cfg)
    labels[turn] = labels[turn] | {harm}
    after = evaluate_policies(call, signals(call, labels), cfg)
    assert ids(before) <= ids(after)
    assert VERDICTS.index(verdict_of(after)) >= VERDICTS.index(verdict_of(before))
