"""Hindi (Devanagari script) support.

Voice agents in India hear and speak English, Hindi and Hinglish. ASR engines
often return Hindi in Devanagari script ("पैसे नहीं दिए तो..."). We transliterate
Devanagari into the same romanised Hinglish the models are trained on
("paise nahin die to..."), so one model covers all three. The rules are the
common informal romanisation (aa->a, word-final schwa dropped).
"""
from __future__ import annotations

import re

_CONS = {"क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh",
         "ञ": "n", "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d",
         "ध": "dh", "न": "n", "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r",
         "ल": "l", "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h"}
_NUKTA = {"क": "q", "ख": "kh", "ग": "g", "ज": "z", "फ": "f", "ड": "r", "ढ": "rh"}
_VOWELS = {"अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ए": "e", "ऐ": "ai", "ओ": "o",
           "औ": "au", "ऋ": "ri"}
_MATRAS = {"ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
           "ृ": "ri", "ॉ": "o"}
_MARKS = {"ं": "n", "ँ": "n", "ः": "h", "।": ".", "॥": "."}
_VIRAMA, _NUKTA_SIGN = "्", "़"
_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_HAS_DEVA = re.compile(r"[ऀ-ॿ]")


def has_devanagari(text: str) -> bool:
    return bool(_HAS_DEVA.search(text))


def deva_digits(text: str) -> str:
    return text.translate(_DIGITS)


def to_latin(text: str) -> str:
    text = deva_digits(text)
    out: list[str] = []
    chars = list(text)
    i = 0
    while i < len(chars):
        ch = chars[i]
        if ch in _CONS:
            base = ch
            roman = _CONS[ch]
            j = i + 1
            if j < len(chars) and chars[j] == _NUKTA_SIGN:
                roman = _NUKTA.get(base, roman)
                j += 1
            nxt = chars[j] if j < len(chars) else ""
            if nxt in _MATRAS:
                out.append(roman + _MATRAS[nxt])
                j += 1
            elif nxt == _VIRAMA:
                out.append(roman)
                j += 1
            elif nxt in _CONS or nxt in _MARKS and nxt not in "।॥":
                out.append(roman + "a")          # inherent vowel inside a word
            else:
                out.append(roman)                # word-final: schwa dropped
            i = j
            continue
        if ch in _VOWELS:
            out.append(_VOWELS[ch])
        elif ch in _MARKS:
            out.append(_MARKS[ch])
        elif ch == _NUKTA_SIGN or ch == _VIRAMA:
            pass
        else:
            out.append(ch)
        i += 1
    return "".join(out)


# ---- the reverse direction, only used to *generate* adversarial test lines ----
_R_CONS = [("chh", "छ"), ("kh", "ख"), ("gh", "घ"), ("ch", "च"), ("jh", "झ"), ("th", "थ"), ("dh", "ध"),
           ("ph", "फ"), ("bh", "भ"), ("sh", "श"), ("k", "क"), ("g", "ग"), ("c", "क"), ("j", "ज"),
           ("t", "त"), ("d", "द"), ("n", "न"), ("p", "प"), ("b", "ब"), ("m", "म"), ("y", "य"), ("r", "र"),
           ("l", "ल"), ("v", "व"), ("w", "व"), ("s", "स"), ("h", "ह"), ("f", "फ़"), ("z", "ज़"), ("q", "क़"),
           ("x", "क्स")]
_R_VOW = [("aa", "आ", "ा"), ("ai", "ऐ", "ै"), ("au", "औ", "ौ"), ("ee", "ई", "ी"), ("oo", "ऊ", "ू"),
          ("a", "अ", ""), ("i", "इ", "ि"), ("u", "उ", "ु"), ("e", "ए", "े"), ("o", "ओ", "ो")]


def _word_to_deva(word: str) -> str:
    w, out, i, after_cons = word.lower(), [], 0, False
    while i < len(w):
        for lat, dev in _R_CONS:
            if w.startswith(lat, i):
                if after_cons:
                    out.append(_VIRAMA)
                out.append(dev)
                i += len(lat)
                after_cons = True
                break
        else:
            for lat, indep, matra in _R_VOW:
                if w.startswith(lat, i):
                    out.append(matra if after_cons else indep)
                    i += len(lat)
                    after_cons = False
                    break
            else:
                out.append(w[i])
                i += 1
                after_cons = False
    return "".join(out)


def to_devanagari(text: str) -> str:
    return re.sub(r"[A-Za-z]+", lambda m: _word_to_deva(m.group(0)), text)
