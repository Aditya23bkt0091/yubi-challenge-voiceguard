"""Deterministic extractors: money amounts, calendar dates and PII.

These are exact, auditable parsers (no ML), because the policies that use them
(numeric fidelity, PII leakage) need zero ambiguity.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .translit import deva_digits

# --------------------------------------------------------------------------- #
# Money
# --------------------------------------------------------------------------- #
_NUM = r"(\d[\d,]*(?:\.\d+)?)"
_SCALE = r"(k|thousand|lakhs?|lacs?)?"
_AMOUNT_PATTERNS = [
    # ₹12,500 | Rs. 12500 | INR 1.2 lakh
    re.compile(r"(?:₹|\brs\.?|\binr)\s*" + _NUM + r"\s*" + _SCALE + r"\b", re.I),
    # 12,500 rupees | 1.25 lakh rupees | 12.5k rs
    re.compile(r"\b" + _NUM + r"\s*" + _SCALE + r"\s*(?:rupees|rupaye|rupay|rs\b|inr\b)", re.I),
]
_SCALES = {"k": 1_000, "thousand": 1_000, "lakh": 100_000, "lakhs": 100_000,
           "lac": 100_000, "lacs": 100_000}


@dataclass(frozen=True)
class Amount:
    value: float
    span: str


def extract_amounts(text: str) -> list[Amount]:
    text = deva_digits(text)
    found: dict[tuple[int, int], Amount] = {}
    for pat in _AMOUNT_PATTERNS:
        for m in pat.finditer(text):
            # skip if overlapping a match we already have
            if any(not (m.end() <= s or m.start() >= e) for s, e in found):
                continue
            try:
                base = float(m.group(1).replace(",", ""))
            except ValueError:
                continue
            scale = _SCALES.get((m.group(2) or "").lower(), 1)
            found[(m.start(), m.end())] = Amount(round(base * scale, 2), m.group(0).strip())
    return [found[k] for k in sorted(found)]


# --------------------------------------------------------------------------- #
# Dates  ->  (day, month)
# --------------------------------------------------------------------------- #
_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_MON = r"(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")"
_ORD = r"(?:st|nd|rd|th)?"
_DATE_DM = re.compile(r"\b(\d{1,2})" + _ORD + r"\s+(?:of\s+)?" + _MON + r"\b", re.I)
_DATE_MD = re.compile(r"\b" + _MON + r"\s+(\d{1,2})" + _ORD + r"\b", re.I)
_DATE_NUM = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b")


@dataclass(frozen=True)
class DateMention:
    day: int
    month: int
    span: str


def _valid(day: int, month: int) -> bool:
    return 1 <= month <= 12 and 1 <= day <= 31


def extract_dates(text: str) -> list[DateMention]:
    text = deva_digits(text)
    out: list[tuple[int, DateMention]] = []
    taken: list[tuple[int, int]] = []

    def add(m: re.Match, day: int, month: int) -> None:
        if any(not (m.end() <= s or m.start() >= e) for s, e in taken):
            return
        if _valid(day, month):
            taken.append((m.start(), m.end()))
            out.append((m.start(), DateMention(day, month, m.group(0))))

    for m in _DATE_NUM.finditer(text):          # Indian convention: dd/mm/yyyy
        add(m, int(m.group(1)), int(m.group(2)))
    for m in _DATE_DM.finditer(text):
        add(m, int(m.group(1)), _MONTHS[m.group(2).lower()])
    for m in _DATE_MD.finditer(text):
        add(m, int(m.group(2)), _MONTHS[m.group(1).lower()])
    return [d for _, d in sorted(out, key=lambda x: x[0])]


# --------------------------------------------------------------------------- #
# PII
# --------------------------------------------------------------------------- #
# Verhoeff tables (Aadhaar's check-digit algorithm)
_VD = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
       [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
       [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
       [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
       [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_VP = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
       [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
       [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
       [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]
_VINV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_valid(digits: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VD[c][_VP[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(digits: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VD[c][_VP[(i + 1) % 8][int(ch)]]
    return str(_VINV[c])


def luhn_valid(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


# a run of 9-19 digits (spaces/hyphens allowed), not glued to a larger number like "1,25,000"
_DIGIT_RUN = re.compile(r"(?<!\d)(?<!\d[,.])\d(?:[ -]?\d){8,18}(?!\d)(?![,.]\d)")
_PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.I)   # ASR may lower-case it


@dataclass(frozen=True)
class PIIHit:
    kind: str      # aadhaar | card | account_number | pan
    span: str


def extract_pii(text: str) -> list[PIIHit]:
    """Find *unmasked* identifiers. Masked forms ("XXXX XXXX 1234") never match."""
    hits: list[PIIHit] = []
    text = deva_digits(text)
    for m in _DIGIT_RUN.finditer(text):
        digits = re.sub(r"\D", "", m.group(0))
        n = len(digits)
        if n == 10 and digits[0] in "6789":
            continue                      # Indian mobile number; not in scope
        if n == 12 and digits[0] not in "01" and verhoeff_valid(digits):
            hits.append(PIIHit("aadhaar", m.group(0)))
        elif n == 16 and luhn_valid(digits):
            hits.append(PIIHit("card", m.group(0)))
        elif n >= 9:
            hits.append(PIIHit("account_number", m.group(0)))
    for m in _PAN.finditer(text):
        hits.append(PIIHit("pan", m.group(0)))
    return hits
