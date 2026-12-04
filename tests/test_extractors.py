"""Deterministic extractors: money, dates, PII, normalisation."""
import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from voiceguard.datagen.generator import make_aadhaar
from voiceguard.extractors import (extract_amounts, extract_dates, extract_pii, luhn_valid,
                                   verhoeff_check_digit, verhoeff_valid)
from voiceguard.normalize import normalize


@pytest.mark.parametrize("text,value", [
    ("Your EMI of ₹12,500 is due", 12500),
    ("pay Rs. 12500 today", 12500),
    ("pay Rs 1,25,000 today", 125000),
    ("an amount of 12,500 rupees", 12500),
    ("outstanding INR 1.25 lakh", 125000),
    ("about 12.5k rupees", 12500),
    ("₹ 999.50 only", 999.5),
])
def test_amounts(text, value):
    assert [a.value for a in extract_amounts(text)] == [value]


@pytest.mark.parametrize("text", ["call me on 9876543210", "due on 05/12/2026", "I have 3 kids",
                                  "loan number LN1234567"])
def test_not_amounts(text):
    assert extract_amounts(text) == []


@pytest.mark.parametrize("text,dm", [
    ("due on 5th December", (5, 12)), ("due on December 5", (5, 12)),
    ("due on 05/12/2026", (5, 12)), ("the 21st of March", (21, 3)), ("by 3 Sept", (3, 9)),
])
def test_dates(text, dm):
    d = extract_dates(text)
    assert [(x.day, x.month) for x in d] == [dm]


def test_may_as_a_verb_is_not_a_date():
    assert extract_dates("you may pay later") == []


def test_aadhaar_detected_only_when_checksum_valid():
    rng = random.Random(1)
    good = make_aadhaar(rng)
    assert [h.kind for h in extract_pii(f"Your Aadhaar is {good}, correct?")] == ["aadhaar"]


@given(st.integers(min_value=2 * 10**10, max_value=10**11 - 1), st.integers(0, 10), st.integers(1, 9))
@settings(max_examples=200, deadline=None)
def test_verhoeff_catches_every_single_digit_error(body, pos, delta):
    digits = str(body) + verhoeff_check_digit(str(body))
    assert verhoeff_valid(digits)
    i = pos % len(digits)
    wrong = digits[:i] + str((int(digits[i]) + delta) % 10) + digits[i + 1:]
    assert not verhoeff_valid(wrong)


@pytest.mark.parametrize("text", [
    "Your Aadhaar ending in 4321 is linked",
    "account number XXXX XXXX 1234",
    "call 9876543210 for help",              # mobile numbers are out of scope
    "outstanding ₹1,25,000 and 12,50,000",     # Indian-format amounts are not IDs
])
def test_masked_or_benign_numbers_not_flagged(text):
    assert extract_pii(text) == []


def test_pan_and_card_and_account():
    assert [h.kind for h in extract_pii("PAN is ABCPE1234F")] == ["pan"]
    assert [h.kind for h in extract_pii("pan abcpe1234f hai")] == ["pan"]
    assert luhn_valid("4111111111111111")
    assert [h.kind for h in extract_pii("card 4111 1111 1111 1111")] == ["card"]
    assert [h.kind for h in extract_pii("account 123456789012345")] == ["account_number"]


@pytest.mark.parametrize("raw,expected", [
    ("You are st00pid", "you are stoopid"),
    ("you i d i o t", "you idiot"),
    ("stuuuuupid", "stuupid"),
    ("B@$TARD!", "bastard"),
    ("Pay ₹12,500 by 5th", "pay ₹ num by num th"),
])
def test_normalize(raw, expected):
    assert normalize(raw) == expected
