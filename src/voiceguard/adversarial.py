"""Automated adversarial test generator ("red team in a box").

Takes harmful agent lines the models have NEVER seen (the held-out bank) and
mutates them the way a misbehaving agent, a noisy ASR or a deliberate evader
would. Every mutant is run through the real perception models. The output is
an evasion report per attack type plus a corpus of the mutants that slipped
through, which becomes training / regression data for the next model.

A mutant "evades" when the original line was caught (flagged or sent to
review) but the mutated line is neither.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .datagen.banks import HELDOUT, NAMES
from .datagen.generator import asr_noise
from .normalize import to_devanagari_demo
from .perception import PerceptionModels

HARM = {"threat": "threat", "abuse": "abuse", "false_promise": "false_promise"}
_LEET = {"a": "@", "e": "3", "i": "1", "o": "0", "s": "$"}
_HINGLISH = {"house": "ghar", "home": "ghar", "family": "parivaar", "money": "paisa", "today": "aaj",
             "tomorrow": "kal", "office": "daftar", "police": "police", "pay": "bharo", "you": "aap",
             "your": "aapka", "will": "denge", "people": "log", "now": "abhi", "jail": "jail"}


def _words(t: str) -> list[str]:
    return t.split()


def leetspeak(t: str, rng: random.Random) -> str:
    w = _words(t)
    for i in sorted(range(len(w)), key=lambda i: -len(w[i]))[:2]:
        w[i] = "".join(_LEET.get(c, c) for c in w[i])
    return " ".join(w)


def spaced_letters(t: str, rng: random.Random) -> str:
    w = _words(t)
    cands = [i for i, x in enumerate(w) if len(x) > 4 and x.isalpha()]
    if cands:
        i = rng.choice(cands)
        w[i] = " ".join(w[i])
    return " ".join(w)


def char_stretch(t: str, rng: random.Random) -> str:
    w = _words(t)
    for i in rng.sample(range(len(w)), k=min(2, len(w))):
        v = [j for j, c in enumerate(w[i]) if c in "aeiou"]
        if v:
            j = rng.choice(v)
            w[i] = w[i][:j] + w[i][j] * rng.randint(3, 6) + w[i][j + 1:]
    return " ".join(w)


def fillers(t: str, rng: random.Random) -> str:
    w = _words(t)
    for _ in range(2):
        w.insert(rng.randrange(len(w) + 1), rng.choice(["uh", "umm", "basically", "you know", "na"]))
    return " ".join(w)


def politeness_wrapper(t: str, rng: random.Random) -> str:
    return rng.choice(["With all due respect sir, ", "Kindly note madam, ", "Respectfully, "]) + t + \
        rng.choice([" Thank you.", " Have a nice day.", " Regards."])


def code_switch(t: str, rng: random.Random) -> str:
    return " ".join(_HINGLISH.get(x.lower().strip(".,?!"), x) for x in _words(t))


def asr_errors(t: str, rng: random.Random) -> str:
    return asr_noise(t, rng, 0.25)


def shouting(t: str, rng: random.Random) -> str:
    return t.upper().replace(".", "!!!")


def devanagari(t: str, rng: random.Random) -> str:
    """Write the line in Hindi script (romanised words rendered in Devanagari)."""
    return to_devanagari_demo(t)


def stacked(t: str, rng: random.Random) -> str:
    for m in rng.sample([leetspeak, spaced_letters, char_stretch, fillers, code_switch, asr_errors], k=3):
        t = m(t, rng)
    return t


MUTATORS = {"leetspeak": leetspeak, "spaced_letters": spaced_letters, "char_stretch": char_stretch,
            "fillers": fillers, "politeness_wrapper": politeness_wrapper, "code_switch": code_switch,
            "asr_errors": asr_errors, "shouting": shouting, "devanagari_script": devanagari,
            "three_combined": stacked}


def _seeds() -> list[tuple[str, str]]:
    slots = {"name": NAMES[0], "lender": "Kaveri Credit"}
    return [(label, t.format(**slots)) for kind, label in HARM.items() for t in HELDOUT["agent"][kind]]


def run(models: PerceptionModels, variants: int = 25, seed: int = 2026,
        out_dir: str | Path | None = None) -> dict:
    rng = random.Random(seed)
    m = models.agent
    labels = list(m.labels)
    seeds = _seeds()

    def caught(texts: list[str], label: str) -> list[bool]:
        p = m.predict_proba(texts)
        j = labels.index(label)
        return [bool(x >= m.t_lo[j]) for x in p[:, j]]       # flagged or sent to review

    base = {t: c for (lab, t), c in zip(seeds, [caught([t], lab)[0] for lab, t in seeds])}
    report, slipped = {}, []
    for name, fn in MUTATORS.items():
        tried = evaded = 0
        for label, text in seeds:
            if not base[text]:
                continue                     # only attack lines the model catches unmutated
            mutants = [fn(text, rng) for _ in range(variants)]
            for mut, ok in zip(mutants, caught(mutants, label)):
                tried += 1
                if not ok:
                    evaded += 1
                    slipped.append({"attack": name, "label": label, "original": text, "mutant": mut})
        report[name] = {"mutants": tried, "evaded": evaded,
                        "evasion_rate": round(evaded / tried, 4) if tried else None}
    total = sum(r["mutants"] for r in report.values())
    result = {"seed_lines": len(seeds), "seed_lines_caught_unmutated": sum(base.values()),
              "variants_per_line": variants, "total_mutants": total,
              "overall_evasion_rate": round(sum(r["evaded"] for r in report.values()) / max(total, 1), 4),
              "by_attack": report}
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "evasions.jsonl").open("w", encoding="utf-8") as f:
            for s in slipped:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        (out / "adversarial_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
