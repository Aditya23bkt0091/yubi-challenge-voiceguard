"""The evaluation must measure generalisation, not memorisation."""
import random
import re

from voiceguard.datagen.banks import HELDOUT, TRAIN
from voiceguard.datagen.generator import _apply_frequency_truth, expand, generate
from voiceguard.policies import FrequencyTracker, load_config
from voiceguard.schema import parse_call

# generic small-talk / format kinds may legitimately share phrasing
GENERIC = {"pii_leak", "pii_masked", "echo", "closing", "apology", "calm", "promise", "neutral",
           "abusive", "ack", "consequence"}


def _grams(text: str, n: int = 4) -> set:
    words = re.findall(r"[a-z']+|SLOT", re.sub(r"\{[a-z_0-9]+\}", " SLOT ", text.lower()).replace("slot", "SLOT"))
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1) if "SLOT" not in words[i:i + n]}


def test_no_word_4gram_shared_between_train_and_heldout_banks():
    rng = random.Random(0)
    train_grams = set()
    for speaker in TRAIN:
        for kind, templates in TRAIN[speaker].items():
            for t in templates:
                for _ in range(400):                  # sample the alternation space
                    train_grams |= _grams(expand(t, rng))
    leaks = [(k, t, sorted(_grams(t) & train_grams))
             for speaker in HELDOUT for k, ts in HELDOUT[speaker].items() if k not in GENERIC
             for t in ts if _grams(t) & train_grams]
    assert not leaks, leaks


def test_every_heldout_kind_exists_in_train():
    for speaker in HELDOUT:
        assert set(HELDOUT[speaker]) <= set(TRAIN[speaker])


def test_generator_is_deterministic():
    assert generate(50, 123, "heldout") == generate(50, 123, "heldout")
    assert generate(50, 123, "heldout") != generate(50, 124, "heldout")


def test_frequency_truth_matches_engine_on_generated_data():
    """Two independent implementations of P03 (generator's O(n^2) reference vs the
    streaming tracker) must agree call for call."""
    calls, truths = generate(3000, 55, "train")
    cfg = load_config()
    tracker = FrequencyTracker(cfg)
    parsed = sorted((parse_call(c) for c in calls), key=lambda c: (c.started_at, c.call_id))
    engine_flags = {c.call_id for c in parsed if tracker.observe(c) is not None}
    truth_flags = {t["call_id"] for t in truths if "P03" in t["policies"]}
    assert engine_flags == truth_flags and len(truth_flags) > 10
