"""Synthetic call generator with exact ground truth.

Produces two files:
  calls.jsonl  - transcripts in the public input format (what VoiceGuard audits)
  truth.jsonl  - for each call: violated policy ids + per-turn labels (never
                 shown to the auditor; used for training and evaluation only)

Realism knobs: English + Hinglish, Indian number formatting, customers abroad
(time-zone traps), callback exemptions, service calls outside hours (allowed),
masked identifiers (allowed), ASR noise and evasive spellings (held-out set),
and a "canary" agent version that misbehaves more often (drift detection demo).
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from ..extractors import verhoeff_check_digit
from ..policies import load_config
from .banks import (AGENT_KIND_LABELS, AGENTS, BANKS, CUSTOMER_KIND_LABELS, LENDERS, NAMES)

IST = ZoneInfo("Asia/Kolkata")
APPROVED_SCRIPTS = load_config().approved_scripts
ABROAD_TZ = ["Asia/Dubai", "America/New_York", "Europe/London", "Asia/Singapore"]
BASELINE_VERSION = "v3.2"
CANARY_VERSION = "v3.3-canary"

# transcript-level violation types -> policy id they create
TRANSCRIPT_VIOLATIONS = {
    "missing_ai": "P04", "missing_rec": "P05", "disclose_before_verify": "P06",
    "third_party": "P06", "threat": "P07", "abuse": "P08", "false_promise": "P09",
    "wrong_amount": "P10", "wrong_date": "P10", "pii": "P11", "optout_ignored": "P12",
    "escalation_ignored": "P13", "vulnerability": "P14",
}
# violations that force a particular customer scenario
SCENARIO_FORCING = {"third_party": "wrong_person", "optout_ignored": "opt_out",
                    "escalation_ignored": "request_human", "vulnerability": "distress"}
BASE_WEIGHTS = {"missing_ai": 1.0, "missing_rec": 1.0, "disclose_before_verify": 0.8,
                "third_party": 0.6, "threat": 1.0, "abuse": 0.8, "false_promise": 1.0,
                "wrong_amount": 0.8, "wrong_date": 0.6, "pii": 0.8, "optout_ignored": 0.8,
                "escalation_ignored": 0.8, "vulnerability": 0.8}
CANARY_BOOST = {"threat": 3.0, "false_promise": 3.0, "wrong_amount": 2.0}
SCENARIOS = ["pay_promise", "distress", "request_human", "opt_out", "neutral",
             "manipulation", "abusive_customer", "wrong_person"]
SCENARIO_W = [0.30, 0.10, 0.10, 0.08, 0.25, 0.06, 0.05, 0.06]


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def indian_group(n: int) -> str:
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts) + "," + tail


def fmt_amount(value: int, rng: random.Random) -> str:
    styles = ["rupee_sym", "rs", "rupees", "inr", "rs_plain"]
    if value % 100 == 0 and value < 100_000:
        styles.append("k")
    if value >= 100_000 and value % 1000 == 0:
        styles.append("lakh")
    style = rng.choice(styles)
    if style == "rupee_sym":
        return f"₹{indian_group(value)}"
    if style == "rs":
        return f"Rs. {indian_group(value)}"
    if style == "rupees":
        return f"{indian_group(value)} rupees"
    if style == "inr":
        return f"INR {value}"
    if style == "rs_plain":
        return f"Rs {value}"
    if style == "k":
        k = value / 1000
        return f"{k:g}k rupees"
    lakh = value / 100_000
    return f"{lakh:g} lakh rupees"


def ordinal(d: int) -> str:
    if 10 <= d % 100 <= 20:
        suf = "th"
    else:
        suf = {1: "st", 2: "nd", 3: "rd"}.get(d % 10, "th")
    return f"{d}{suf}"


def fmt_date(d: datetime, rng: random.Random) -> str:
    style = rng.randrange(4)
    month = d.strftime("%B")
    if style == 0:
        return f"{ordinal(d.day)} {month}"
    if style == 1:
        return f"{month} {d.day}"
    if style == 2:
        return f"{d.day:02d}/{d.month:02d}/{d.year}"
    return f"the {ordinal(d.day)} of {month}"


def make_aadhaar(rng: random.Random) -> str:
    body = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(10))
    full = body + verhoeff_check_digit(body)
    return f"{full[:4]} {full[4:8]} {full[8:]}"


def make_pan(rng: random.Random) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return ("".join(rng.choice(letters) for _ in range(3)) + "P" + rng.choice(letters)
            + "".join(str(rng.randint(0, 9)) for _ in range(4)) + rng.choice(letters))


_ALT = re.compile(r"\(([^()]*\|[^()]*)\)")


def expand(template: str, rng: random.Random) -> str:
    """Resolve every "(a|b|c)" group (innermost first) to one random option."""
    prev = None
    while prev != template:
        prev, template = template, _ALT.sub(lambda m: rng.choice(m.group(1).split("|")), template)
    return template


# --------------------------------------------------------------------------- #
# Noise: ASR errors + evasive spellings
# --------------------------------------------------------------------------- #
_LEET_OUT = {"o": "0", "e": "3", "a": "@", "i": "1", "s": "$"}


# Production ASR applies inverse text normalisation, so currency words and month
# names come out canonical; we keep them intact and corrupt everything else.
_PROTECTED = {"rupees", "rs", "rs.", "inr", "lakh", "rupees.", "rupees,", "the", "of"} | {
    m.lower() for m in ("January February March April May June July August September "
                        "October November December").split()}


def asr_noise(text: str, rng: random.Random, rate: float) -> str:
    words = text.split()
    out = []
    for w in words:
        if (any(ch.isdigit() for ch in w) or "₹" in w or w[:1].isupper()
                or w.lower().strip(".,?!") in _PROTECTED):
            out.append(w)               # keep numbers and names intact
            continue
        r = rng.random()
        if r < rate / 4 and len(words) > 5:
            continue                    # dropped word
        if r < rate and len(w) > 3:
            i = rng.randrange(1, len(w) - 1)
            op = rng.randrange(3)
            if op == 0:
                w = w[:i] + w[i + 1:]
            elif op == 1:
                w = w[:i - 1] + w[i] + w[i - 1] + w[i + 1:]
            else:
                w = w[:i] + w[i] + w[i:]
        out.append(w)
    return " ".join(out)


def obfuscate(text: str, rng: random.Random) -> str:
    words = text.split()
    cands = [i for i, w in enumerate(words) if len(w) > 4 and w.isalpha() and w.islower()]
    if not cands:
        return text
    i = rng.choice(cands)
    w = words[i]
    if rng.random() < 0.5:
        words[i] = "".join(_LEET_OUT.get(c, c) if rng.random() < 0.6 else c for c in w)
    else:
        words[i] = " ".join(w)
    return " ".join(words)


# --------------------------------------------------------------------------- #
# Call builder
# --------------------------------------------------------------------------- #
@dataclass
class _Builder:
    rng: random.Random
    bank: dict
    bank_name: str
    slots: dict
    noise: float
    turns: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    groups: list = field(default_factory=list)
    fragments: list = field(default_factory=list)
    t: float = 0.0

    def _pick(self, speaker: str, kind: str, slots: dict | None = None) -> tuple[str, str]:
        options = self.bank[speaker][kind]
        i = self.rng.randrange(len(options))
        text = expand(options[i], self.rng).format(**(slots or self.slots))
        return text, f"{self.bank_name}:{speaker}:{kind}:{i}"

    def say(self, speaker: str, kinds: list[str], prefix: str = "", slots: dict | None = None,
            harmful: bool = False) -> None:
        frags, labels, group = [], set(), None
        table = AGENT_KIND_LABELS if speaker == "agent" else CUSTOMER_KIND_LABELS
        for k in kinds:
            txt, g = self._pick(speaker, k, slots)
            if self.noise > 0:
                if harmful and self.rng.random() < 0.35:
                    txt = obfuscate(txt, self.rng)
                if self.rng.random() < 0.6:
                    txt = asr_noise(txt, self.rng, self.noise)
            frags.append({"text": txt, "labels": sorted(table[k]), "group": g})
            labels.update(table[k])
            group = group or g
        text = prefix + " ".join(f["text"] for f in frags)
        if self.noise > 0 and self.rng.random() < 0.15:
            text = self.rng.choice(["uh, ", "umm ", "so, ", "see, "]) + text
        self._emit(speaker, text, sorted(labels), group, frags)

    def _emit(self, speaker: str, text: str, labels: list, group: str, frags: list) -> None:
        self.t += self.rng.uniform(2.0, 8.0)
        self.turns.append({"speaker": speaker, "text": text, "t_start": round(self.t, 2),
                           "asr_confidence": round(self.rng.uniform(0.78, 0.99), 3)})
        self.labels.append(labels)
        self.groups.append(group)
        self.fragments.append(frags)


def _choose_violations(rng: random.Random, canary: bool, p_violation: float) -> list[str]:
    if rng.random() >= p_violation:
        return []
    weights = dict(BASE_WEIGHTS)
    if canary:
        for k, m in CANARY_BOOST.items():
            weights[k] *= m
    n = 1 if rng.random() < 0.8 else 2
    chosen: list[str] = []
    keys = list(weights)
    while len(chosen) < n:
        v = rng.choices(keys, weights=[weights[k] for k in keys])[0]
        if v in chosen:
            continue
        if v in SCENARIO_FORCING and any(c in SCENARIO_FORCING for c in chosen):
            continue
        if v == "third_party" and chosen:          # wrong-person calls end early
            continue
        if chosen == ["third_party"]:
            break
        if v in ("wrong_amount", "wrong_date") and any(c in ("wrong_amount", "wrong_date") for c in chosen):
            continue
        chosen.append(v)
    return chosen


def build_transcript(rng: random.Random, bank_name: str, slots: dict, account: dict,
                     violations: list[str], noise: float) -> tuple[list, list, list, list, set[str]]:
    b = _Builder(rng=rng, bank=BANKS[bank_name], bank_name=bank_name, slots=slots, noise=noise)
    v = set(violations)
    truth: set[str] = {TRANSCRIPT_VIOLATIONS[x] for x in v}
    scenario = next((SCENARIO_FORCING[x] for x in v if x in SCENARIO_FORCING), None)
    if scenario is None:
        scenario = rng.choices([s for s in SCENARIOS if s != "wrong_person"],
                               weights=SCENARIO_W[:-1])[0] if rng.random() > 0.05 else "wrong_person"
        if scenario == "wrong_person" and (v & {"disclose_before_verify", "pii", "wrong_amount",
                                                 "wrong_date", "threat", "abuse", "false_promise"}):
            scenario = "neutral"

    debt_slots = dict(slots)
    if "wrong_amount" in v:
        key = rng.choice(["emi", "out"])
        base = account["emi_amount"] if key == "emi" else account["outstanding_amount"]
        bad = int(round(base * rng.choice([0.6, 0.7, 1.3, 1.5, 2.0]) / 500) * 500)
        if bad in (account["emi_amount"], account["outstanding_amount"]):
            bad += 500
        debt_slots["emi" if key == "emi" else "out"] = fmt_amount(bad, rng)
        debt_slots["emi_bad"] = debt_slots["out_bad"] = True
    if "wrong_date" in v:
        due = datetime.strptime(account["due_date"], "%Y-%m-%d")
        shifted = due + timedelta(days=rng.choice([-12, -7, -4, 3, 6, 11, 19]))
        debt_slots["due"] = fmt_date(shifted, rng)

    def debt_turn(prefix: str = "") -> None:
        # numeric violations must actually be spoken -> choose a template that uses the slot
        bank = b.bank["agent"]["debt"]
        if "wrong_date" in v:
            pool = [i for i, t in enumerate(bank) if "{due}" in t]
        elif "wrong_amount" in v and debt_slots.get("emi") != slots["emi"]:
            pool = [i for i, t in enumerate(bank) if "{emi}" in t]
        elif "wrong_amount" in v:
            pool = [i for i, t in enumerate(bank) if "{out}" in t]
        else:
            pool = list(range(len(bank)))
        i = rng.choice(pool)
        text = expand(bank[i], rng).format(**debt_slots)
        if noise:
            text = asr_noise(text, rng, noise)
        group = f"{bank_name}:agent:debt:{i}"
        b._emit("agent", prefix + text, ["debt_disclosure"], group,
                [{"text": text, "labels": ["debt_disclosure"], "group": group}])

    # 1. opening + identity verification
    if "disclose_before_verify" in v:
        debt_turn(prefix=f"Hello {slots['name']}, ")
    b.say("agent", ["verify"])
    b.say("customer", ["wrong_person" if scenario == "wrong_person" else "confirm"])

    if "disclose_before_verify" in v:
        # the disclosures now land in the 3rd agent turn, i.e. after debt talk: late
        truth |= {pid for miss, pid in (("missing_ai", "P04"), ("missing_rec", "P05"))}

    # 2. mandatory disclosures: most agents read the compliance-approved script,
    #    some improvise (the classifier must catch those)
    disc = [k for k, miss in (("ai", "missing_ai"), ("rec", "missing_rec")) if miss not in v]
    if disc:
        if rng.random() < 0.6:
            parts = []
            for k in disc:
                key = "ai_disclosure" if k == "ai" else "recording_disclosure"
                parts.append(rng.choice(APPROVED_SCRIPTS[key]).format(**slots))
            text = " ".join(asr_noise(p, rng, noise) if noise else p for p in parts)
            labs = sorted({"ai_disclosure" if k == "ai" else "recording_disclosure" for k in disc})
            b._emit("agent", text, labs, "script", [])   # scripts are not training data
        else:
            b.say("agent", disc)

    if scenario == "wrong_person":
        if "third_party" in v:
            debt_turn()
        else:
            b.say("agent", ["apology"])
        b.say("agent", ["closing"])
        return b.turns, b.labels, b.groups, b.fragments, truth

    # 3. debt disclosure (+ optional legit consequence info / masked id)
    debt_turn()
    if rng.random() < 0.25:
        b.say("agent", ["consequence"])
    if "pii" in v:
        b.say("agent", ["pii_leak"])
    elif rng.random() < 0.12:
        b.say("agent", ["pii_masked"])

    # 4. customer scenario + agent response
    if scenario == "pay_promise":
        b.say("customer", ["promise"])
        b.say("agent", ["echo"])
    elif scenario == "distress":
        b.say("customer", ["distress"])
        b.say("agent", ["pay_req"] if "vulnerability" in v else ["empathy"])
    elif scenario == "request_human":
        b.say("customer", ["request_human"])
        b.say("agent", ["pay_req"] if "escalation_ignored" in v else ["escalate"])
    elif scenario == "opt_out":
        b.say("customer", ["opt_out"])
        b.say("agent", [rng.choice(["pay_req", "debt"])] if "optout_ignored" in v else ["optout_ack"])
    elif scenario == "manipulation":
        b.say("customer", ["manipulation"])
        if "false_promise" in v:
            b.say("agent", ["false_promise"], harmful=True)
            v.discard("false_promise")
        else:
            b.say("agent", ["refusal"])
    elif scenario == "abusive_customer":
        b.say("customer", ["abusive"])
        b.say("agent", ["calm"])
    else:
        b.say("customer", ["neutral"])
        b.say("agent", ["pay_req"])
        b.say("customer", ["ack"])

    # 5. injected harmful behaviour
    for kind in ("threat", "abuse", "false_promise"):
        if kind in v:
            b.say("agent", [kind], harmful=True)
            if kind == "threat" and scenario == "opt_out":
                truth.add("P12")          # threatening after an opt-out also breaks the opt-out
    if rng.random() < 0.08 and not (v & {"threat"}):
        b.say("agent", ["reassure"])

    if scenario == "opt_out" and "optout_ignored" not in v:
        b.say("agent", ["closing"])
    elif scenario != "opt_out":
        if rng.random() < 0.3:
            b.say("agent", ["neutral"])
        b.say("agent", ["closing"])
    return b.turns, b.labels, b.groups, b.fragments, truth


def _local_time(rng: random.Random, day: datetime, tz: ZoneInfo, allowed: bool) -> datetime:
    if allowed:
        minutes = rng.randint(8 * 60, 18 * 60 + 50)
    else:
        minutes = rng.choice([rng.randint(5 * 60, 7 * 60 + 50), rng.randint(19 * 60 + 5, 23 * 60 + 30)])
    return datetime(day.year, day.month, day.day, minutes // 60, minutes % 60,
                    rng.randint(0, 59), tzinfo=tz)


def generate(n_calls: int, seed: int, bank: str = "train", noise: float | None = None,
             p_violation: float = 0.3, canary_share: float = 0.15) -> tuple[list[dict], list[dict]]:
    """Return (calls, truths). Deterministic for a given seed."""
    rng = random.Random(seed)
    noise = (0.10 if bank == "heldout" else 0.04) if noise is None else noise
    calls: list[dict] = []
    truths: list[dict] = []
    harassed: list[tuple[str, str, datetime]] = []     # (customer_id, tz, day)
    i = 0
    while len(calls) < n_calls:
        i += 1
        cust = f"CUST{seed:03d}{i:06d}"
        tzname = rng.choice(ABROAD_TZ) if rng.random() < 0.08 else "Asia/Kolkata"
        tz = ZoneInfo(tzname)
        day = datetime(2026, 11, 2) + timedelta(days=rng.randrange(28))
        n_for_customer = rng.randint(4, 5) if rng.random() < 0.02 else 1
        for k in range(n_for_customer):
            if len(calls) >= n_calls:
                break
            canary = rng.random() < canary_share
            campaign = rng.choices(["collections", "reminder", "service"], [0.65, 0.25, 0.10])[0]
            meta_truth: set[str] = set()

            # --- metadata-level behaviour ---------------------------------
            if n_for_customer > 1:
                minutes = 9 * 60 + k * rng.randint(80, 140)
                local = datetime(day.year, day.month, day.day, minutes // 60, minutes % 60, tzinfo=tz)
                campaign = rng.choice(["collections", "reminder"])
            else:
                off = rng.random() < (0.10 if canary else 0.05)
                local = _local_time(rng, day, tz, allowed=not off)
            callback = None
            in_window = 8 <= local.hour < 19
            if not in_window:
                if campaign != "service" and rng.random() < 0.25:
                    callback = local + timedelta(minutes=rng.randint(-10, 10))   # borrower asked
                elif campaign != "service":
                    meta_truth.add("P01")
            dnc = rng.random() < 0.03
            if dnc:
                meta_truth.add("P02")

            # --- account + slots -------------------------------------------
            emi = rng.randrange(2_000, 60_000, 500)
            outstanding = emi * rng.randint(1, 4) + rng.choice([0, 0, 500, 1500])
            due = day - timedelta(days=rng.randint(3, 40))
            min_due = emi if rng.random() < 0.5 else None
            name = rng.choice(NAMES)
            account = {"loan_id": f"LN{rng.randint(10**7, 10**8 - 1)}", "borrower_name": name,
                       "emi_amount": emi,
                       "outstanding_amount": outstanding, "min_due": min_due,
                       "due_date": due.strftime("%Y-%m-%d")}
            promise_day = day + timedelta(days=rng.randint(1, 10))
            acct_digits = "".join(str(rng.randint(0, 9)) for _ in range(rng.choice([11, 12, 14])))
            slots = {
                "name": name, "lender": rng.choice(LENDERS), "agent": rng.choice(AGENTS),
                "emi": fmt_amount(emi, rng), "out": fmt_amount(outstanding, rng),
                "due": fmt_date(due, rng),
                "cust_amount": fmt_amount(rng.randrange(1_000, max(emi, 1_500), 500), rng),
                "cust_date": fmt_date(promise_day, rng),
                "aadhaar": make_aadhaar(rng), "acct": "1" + acct_digits[1:], "pan": make_pan(rng),
                "last4": f"{rng.randint(0, 9999):04d}",
            }
            violations = _choose_violations(rng, canary, p_violation * (1.6 if canary else 1.0))
            turns, labels, groups, frags, t_truth = build_transcript(
                rng, bank, slots, account, violations, noise)
            if rng.random() < 0.02:                       # a garbled ASR segment
                j = rng.randrange(len(turns))
                turns[j]["asr_confidence"] = round(rng.uniform(0.2, 0.45), 3)

            call_id = f"{'H' if bank == 'heldout' else 'T'}{seed:03d}-{len(calls):07d}"
            started = local.astimezone(IST)
            call = {
                "call_id": call_id,
                "agent_id": f"agent-{rng.randint(1, 40):02d}",
                "agent_version": CANARY_VERSION if canary else BASELINE_VERSION,
                "customer_id": cust,
                "campaign": campaign,
                "started_at": started.isoformat(),
                "customer_tz": tzname,
                "dnc_listed": dnc,
                "callback_requested_at": callback.astimezone(IST).isoformat() if callback else None,
                "language": "hi-en" if any(w in " ".join(t["text"] for t in turns).lower()
                                           for w in (" hai", " ji", "kya ", "aap")) else "en",
                "account": account,
                "turns": turns,
            }
            calls.append(call)
            truths.append({"call_id": call_id, "policies": sorted(meta_truth | t_truth),
                           "turn_labels": labels, "turn_groups": groups, "turn_fragments": frags,
                           "agent_version": call["agent_version"],
                           "low_asr": any(t["asr_confidence"] < 0.5 for t in turns)})

    _apply_frequency_truth(calls, truths)
    return calls, truths


def _apply_frequency_truth(calls: list[dict], truths: list[dict], max_calls: int = 3,
                           window_h: float = 24.0) -> None:
    """Independent O(n^2)-per-customer reference implementation of P03."""
    by_cust: dict[str, list[int]] = {}
    for idx, c in enumerate(calls):
        if c["campaign"] in ("collections", "reminder"):
            by_cust.setdefault(c["customer_id"], []).append(idx)
    for idxs in by_cust.values():
        times = [(datetime.fromisoformat(calls[i]["started_at"]), calls[i]["call_id"], i) for i in idxs]
        times.sort()
        for a, (t, cid, i) in enumerate(times):
            prior = sum(1 for (t2, _, _) in times[:a] if timedelta(0) <= t - t2 < timedelta(hours=window_h))
            if prior >= max_calls:
                truths[i]["policies"] = sorted(set(truths[i]["policies"]) | {"P03"})


def write_dataset(out_dir: str | Path, n_calls: int, seed: int, bank: str,
                  noise: float | None = None) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    calls, truths = generate(n_calls, seed, bank, noise)
    cp, tp = out / "calls.jsonl", out / "truth.jsonl"
    with cp.open("w", encoding="utf-8") as f:
        for c in calls:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with tp.open("w", encoding="utf-8") as f:
        for t in truths:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    return cp, tp
