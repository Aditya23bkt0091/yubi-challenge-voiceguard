"""Text normalisation that defeats cheap evasion tricks before the classifiers.

Examples handled:
  "st00pid"      -> "stoopid" -> "stupid"-like char n-grams survive
  "i d i o t"    -> "idiot"
  "stuuuupid"    -> "stuupid"
  "B@$TARD"      -> "bastard"
Digits that are part of real numbers (amounts, dates) are left untouched, so
the numeric checks still see "12,500".
"""
from __future__ import annotations

import re
import unicodedata

from .translit import has_devanagari, to_devanagari, to_latin

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t",
                       "@": "a", "$": "s", "!": "i"})
_HAS_ALPHA = re.compile(r"[a-z]")
_HAS_LEET = re.compile(r"[0-9@$!]")
_SPACED = re.compile(r"\b(?:[a-z] ){2,}[a-z]\b")
_REPEAT = re.compile(r"([a-z])\1{2,}")
_JUNK = re.compile(r"[^\w\s₹.,/]")
_WS = re.compile(r"\s+")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


_NUMERIC_TOKEN = re.compile(r"^₹?\d[\d,./-]*(k|st|nd|rd|th|am|pm|lakh|lakhs)?$")


def _deleet(token: str) -> str:
    core = token.rstrip("!?.,;:\"')").lstrip("\"'(")
    if _NUMERIC_TOKEN.match(core):          # "12.5k", "5th", "10am" are numbers, not leet
        return token
    if _HAS_ALPHA.search(core) and _HAS_LEET.search(core):
        return core.translate(_LEET)
    return token


def to_devanagari_demo(text: str) -> str:
    """Render a romanised line in Devanagari (used by the adversarial generator)."""
    return to_devanagari(text)


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    if has_devanagari(t):
        t = to_latin(t)                    # Hindi script -> romanised Hinglish
    t = t.lower()
    t = " ".join(_deleet(tok) for tok in t.split())
    t = _SPACED.sub(lambda m: m.group(0).replace(" ", ""), t)
    t = _REPEAT.sub(r"\1\1", t)
    t = _NUMBER.sub(" num ", t)            # models learn "an amount", not "12,500"
    t = _JUNK.sub(" ", t)
    return _WS.sub(" ", t).strip()
