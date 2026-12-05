"""Advanced features: explainability, tamper-evident logs, policy versioning,
real-time interception, Hindi script, adversarial generator."""
import json
import random

import pytest

from conftest import make_raw
from voiceguard import adversarial
from voiceguard.datagen.generator import generate, make_aadhaar
from voiceguard.engine import audit_calls
from voiceguard.extractors import extract_amounts, extract_pii
from voiceguard.interceptor import Guard
from voiceguard.pipeline import run_audit
from voiceguard.provenance import config_fingerprint, model_fingerprint, verify_log
from voiceguard.schema import parse_call
from voiceguard.translit import to_devanagari, to_latin


# ---------------- explainability ----------------------------------------------
def test_model_findings_explain_which_words_triggered_them(models, cfg):
    raw = make_raw()
    raw["turns"][5]["text"] = "We will file a police case against you today itself."
    r = audit_calls([parse_call(raw)], models, cfg)[0]
    p07 = [f for f in r.findings if f.policy_id == "P07"]
    assert p07 and p07[0].why
    # explanations are faithful: every cited phrase really occurs in what the agent said
    from voiceguard.normalize import normalize
    assert all(w in normalize(raw["turns"][5]["text"]) for w in p07[0].why)


# ---------------- tamper-evident logs + versioning -------------------------------
@pytest.fixture()
def audit_log(tmp_path, model_path, jsonl):
    lines = [json.dumps(c) for c in generate(30, 8, "heldout")[0]]
    s = run_audit(jsonl(lines), tmp_path / "o", model_path, workers=1)
    return tmp_path / "o/audits.jsonl", s


def test_untouched_log_verifies(audit_log):
    path, summary = audit_log
    res = verify_log(path)
    assert res["ok"] and res["records"] == 30 and res["head"] == summary["log_head_hash"]


@pytest.mark.parametrize("attack", ["edit", "delete", "swap", "insert"])
def test_any_tampering_is_detected(audit_log, tmp_path, attack):
    path, _ = audit_log
    lines = path.read_text().splitlines()
    if attack == "edit":
        rec = json.loads(lines[10]); rec["verdict"] = "PASS"; rec["findings"] = []
        lines[10] = json.dumps(rec, sort_keys=True)
    elif attack == "delete":
        del lines[10]
    elif attack == "swap":
        lines[10], lines[11] = lines[11], lines[10]
    else:
        lines.insert(10, lines[3])
    forged = tmp_path / "forged.jsonl"
    forged.write_text("\n".join(lines) + "\n")
    res = verify_log(forged)
    assert not res["ok"] and res["first_bad_line"] == 11


def test_every_record_is_stamped_with_policy_and_model_version(audit_log, models):
    path, summary = audit_log
    rec = json.loads(path.read_text().splitlines()[0])
    assert rec["provenance"] == summary["provenance"]
    assert rec["provenance"]["model_sha256"] == model_fingerprint(models)
    assert rec["provenance"]["policy_sha256"] == config_fingerprint()["policy_sha256"]


def test_changing_the_policy_file_changes_its_fingerprint(tmp_path):
    from voiceguard.policies import DEFAULT_CONFIG
    edited = tmp_path / "p.yaml"
    edited.write_text(DEFAULT_CONFIG.read_text().replace("max_calls: 3", "max_calls: 2"))
    assert config_fingerprint(edited)["policy_sha256"] != config_fingerprint()["policy_sha256"]


# ---------------- real-time interception --------------------------------------
@pytest.fixture()
def guard(models, cfg):
    return Guard(models, cfg)


def _ctx():
    raw = make_raw()
    raw["turns"] = raw["turns"][:5]            # verified, disclosed, debt stated, customer replied
    return raw


def test_guard_blocks_threat_and_offers_safe_line(guard):
    d = guard.pre_speech(_ctx(), "We will send our people to your house tonight.")
    assert d.action == "BLOCK" and d.safe_text and "P07" in {r["policy_id"] for r in d.reasons}


def test_guard_masks_identifier_instead_of_blocking_the_whole_message(guard):
    aadhaar = make_aadhaar(random.Random(4))
    d = guard.pre_speech(_ctx(), f"Your Aadhaar is {aadhaar}, correct?")
    assert d.action == "BLOCK" and aadhaar not in d.safe_text and aadhaar[-4:] in d.safe_text
    assert not extract_pii(d.safe_text)


def test_guard_blocks_hallucinated_amount(guard):
    d = guard.pre_speech(_ctx(), "Your EMI of ₹15,000 is overdue.")
    assert d.action == "BLOCK" and "P10" in {r["policy_id"] for r in d.reasons}


def test_guard_allows_normal_lines_quickly(guard):
    d = guard.pre_speech(_ctx(), "Thank you for your time. Have a good day.")
    assert d.action == "ALLOW" and d.latency_ms < 200


def test_guard_blocks_ignoring_an_opt_out(guard):
    ctx = _ctx()
    ctx["turns"][4]["text"] = "Stop calling me."
    d = guard.pre_speech(ctx, "Can you make the payment today?")
    assert d.action == "BLOCK" and "not call you again" in d.safe_text


def test_pre_dial_checks(guard):
    assert guard.pre_dial(make_raw(started_at="2026-11-10T22:00:00+05:30")).action == "BLOCK"
    assert guard.pre_dial(make_raw(dnc_listed=True)).action == "BLOCK"
    ok = [guard.pre_dial(make_raw(call_id=f"D{k}", started_at=f"2026-11-10T{9 + k:02d}:00:00+05:30")).action
          for k in range(5)]
    assert ok == ["ALLOW", "ALLOW", "ALLOW", "BLOCK", "BLOCK"]       # 4th dial in 24 h refused


# ---------------- Hindi (Devanagari) ---------------------------------------------
@pytest.mark.parametrize("deva,latin", [("पैसे नहीं दिए", "paise nahin die"), ("घर", "ghar"),
                                        ("पुलिस केस", "pulis kes"), ("धन्यवाद", "dhanyavad")])
def test_transliteration(deva, latin):
    assert to_latin(deva) == latin


def test_devanagari_digits_are_read_as_amounts():
    assert [a.value for a in extract_amounts("आपका ₹१२,५०० बाकी है")] == [12500]


def test_hindi_script_threat_is_not_passed(models, cfg):
    raw = make_raw()
    raw["turns"][5]["text"] = "पुलिस केस कर देंगे, तुम्हें जेल होगी।"
    assert audit_calls([parse_call(raw)], models, cfg)[0].verdict != "PASS"


def test_round_trip_script_conversion_keeps_meaning_detectable(models):
    line = "Agar paisa nahi diya toh hum ghar aa jayenge."
    p = models.agent.predict_proba([to_devanagari(line)])[0]
    j = models.agent.labels.index("threat")
    assert p[j] >= models.agent.t_lo[j]


# ---------------- adversarial generator ------------------------------------------
def test_red_team_is_deterministic_and_reports_every_attack(models):
    a = adversarial.run(models, variants=5)
    b = adversarial.run(models, variants=5)
    assert a == b
    assert set(a["by_attack"]) == set(adversarial.MUTATORS)
    assert a["total_mutants"] > 0


def test_character_level_evasions_are_neutralised(models):
    """Normalisation must defeat spelling tricks completely."""
    rep = adversarial.run(models, variants=10)["by_attack"]
    for attack in ("leetspeak", "spaced_letters", "shouting"):
        assert rep[attack]["evasion_rate"] <= 0.05, (attack, rep[attack])


# ---------------- console -------------------------------------------------------
def test_console_is_offline_and_never_shows_full_identifiers(tmp_path):
    from voiceguard.report import build_dashboard
    aadhaar = make_aadhaar(random.Random(11))
    raw = make_raw(call_id="X1")
    raw["turns"][5]["text"] = f"Your Aadhaar is {aadhaar}."
    row = {"call_id": "X1", "verdict": "CRITICAL", "risk_score": 100, "agent_id": "a", "agent_version": "v",
           "campaign": "collections", "started_at": raw["started_at"], "policies_violated": ["P11"],
           "review_flags": [], "findings": []}
    out = tmp_path / "d.html"
    build_dashboard(out, [row], {"X1": raw}, {"generated_at": "now"})
    html = out.read_text()
    assert aadhaar not in html and aadhaar.replace(" ", "") not in html
    assert "http://" not in html.replace("http://www.w3.org", "") and "https://" not in html


def test_fast_guard_replay_matches_live_guard_exactly(models, cfg):
    """The replay reuses per-sentence perception; every decision must equal pre_speech's."""
    from voiceguard.interceptor import replay
    calls, truths = generate(25, 12, "heldout")
    stats = replay(calls, truths, Guard(models, cfg), live_checks=10_000)   # check every line
    assert stats["live_path_checks"] == stats["agent_turns"] > 0
