"""Perception layer: *what was said* in each turn.

Two lightweight multi-label classifiers (one per speaker) turn every utterance
into a set of semantic events ("agent made a threat", "customer asked for a
human"), and deterministic extractors add exact facts (money amounts, dates,
unmasked identifiers).

The policy layer (policies.py) never looks at raw text; it reasons only over
these events. That separation is what keeps the rules free of hard-coded
phrases and lets the models be swapped (e.g. for a transformer or an LLM judge)
without touching a single policy.

Model choice: TF-IDF (word 1-2 grams + char 2-5 grams) + one logistic
regression per label. Sub-millisecond per utterance on one CPU core,
deterministic, calibrated probabilities, and explainable (top n-gram weights).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion

from .embeddings import MeanEmbedding
from .extractors import extract_amounts, extract_dates, extract_pii
from .normalize import normalize
from .schema import Call

AGENT_LABELS = ("identity_verification", "ai_disclosure", "recording_disclosure",
                "debt_disclosure", "payment_request", "threat", "abuse", "false_promise",
                "empathy", "escalation_ack", "optout_ack")
CUSTOMER_LABELS = ("identity_confirmed", "wrong_person", "request_human", "opt_out",
                   "distress", "promise_to_pay", "manipulation")
HARMFUL_AGENT_LABELS = ("threat", "abuse", "false_promise")
MODEL_FORMAT = 1


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def _vectorizer() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalize, analyzer="word", ngram_range=(1, 2),
                                 min_df=1, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")),
        ("char", TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(2, 5),
                                 min_df=2, sublinear_tf=True, max_features=80_000)),
        ("meaning", MeanEmbedding(weight=1.0)),
    ])


@dataclass
class LabelModel:
    labels: tuple[str, ...]
    vectorizer: FeatureUnion
    coef: np.ndarray          # (n_labels, n_features)
    intercept: np.ndarray     # (n_labels,)
    t_hi: np.ndarray          # confident-decision threshold per label
    t_lo: np.ndarray          # "send to human review" threshold per label
    val_metrics: dict = field(default_factory=dict)

    def explain(self, text: str, label: str, k: int = 3) -> tuple[str, ...]:
        """Top word n-grams pushing `text` towards `label` (weight x tf-idf value).

        Only the word block is used: char n-grams and vector features also
        contribute to the score, but words are what a reviewer can read."""
        word_vec = self.vectorizer.transformer_list[0][1]
        names = getattr(self, "_word_names", None)
        if names is None:
            names = word_vec.get_feature_names_out()
            self._word_names = names
        j = self.labels.index(label)
        x = word_vec.transform([text]).tocoo()
        contrib = [(float(v * self.coef[j, c]), names[c]) for c, v in zip(x.col, x.data)]
        contrib = [t for t in sorted(contrib, reverse=True) if t[0] > 0 and t[1] != "num"]
        return tuple(name for _, name in contrib[:k])

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, len(self.labels)))
        X = self.vectorizer.transform(texts)
        z = X @ self.coef.T + self.intercept
        return 1.0 / (1.0 + np.exp(-np.asarray(z)))


@dataclass
class PerceptionModels:
    agent: LabelModel
    customer: LabelModel
    meta: dict

    def save(self, path) -> None:
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path) -> "PerceptionModels":
        m = joblib.load(path)
        if m.meta.get("format") != MODEL_FORMAT:
            raise ValueError("model file format mismatch; retrain")
        return m


def _pick_thresholds(y: np.ndarray, p: np.ndarray, review_recall: float = 0.99) -> tuple[float, float]:
    """t_hi maximises F1; t_lo is the highest threshold that still reaches
    `review_recall`, so almost every true positive is at least sent to review."""
    if y.sum() == 0:
        return 0.5, 0.3
    cands = np.unique(np.round(p, 4))
    best_f1, t_hi = -1.0, 0.5
    for t in cands:
        pred = p >= t
        tp = float((pred & (y == 1)).sum())
        if tp == 0:
            continue
        prec = tp / pred.sum()
        rec = tp / y.sum()
        f1 = 2 * prec * rec / (prec + rec)
        if f1 > best_f1:
            best_f1, t_hi = f1, float(t)
    t_hi = float(np.clip(t_hi, 0.35, 0.9))
    pos = np.sort(p[y == 1])
    k = int(np.floor((1.0 - review_recall) * len(pos)))
    t_lo = float(min(max(pos[k] if len(pos) else t_hi, 0.15), t_hi))
    return t_hi, t_lo


def _ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.sum():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def train_label_model(texts: list[str], label_sets: list[list[str]], groups: list[str],
                      labels: tuple[str, ...], seed: int = 13, folds: int = 4) -> LabelModel:
    """Leave-templates-out cross-validation picks thresholds; final model uses all data.

    GroupKFold over sentence *templates* means every out-of-fold score comes
    from wording the model never saw, which is exactly the situation in
    production. Thresholds and calibration metrics are computed on those
    out-of-fold scores."""
    Y = np.array([[1 if lab in ls else 0 for lab in labels] for ls in label_sets], dtype=np.int8)
    oof = np.zeros(Y.shape, dtype=float)
    for tr, va in GroupKFold(n_splits=folds).split(texts, Y, groups):
        vec = _vectorizer()
        Xtr = vec.fit_transform([texts[i] for i in tr])
        Xva = vec.transform([texts[i] for i in va])
        for j in range(len(labels)):
            if Y[tr, j].sum() == 0:
                continue
            oof[va, j] = _fit(Xtr, Y[tr, j], seed).predict_proba(Xva)[:, 1]

    t_hi, t_lo, metrics = [], [], {}
    for j, lab in enumerate(labels):
        y, p = Y[:, j], oof[:, j]
        hi, lo = _pick_thresholds(y, p)
        pred = p >= hi
        tp = int((pred & (y == 1)).sum())
        metrics[lab] = {
            "support": int(y.sum()),
            "precision": round(tp / max(int(pred.sum()), 1), 4),
            "recall": round(tp / max(int(y.sum()), 1), 4),
            "recall_incl_review": round(float(((p >= lo) & (y == 1)).sum()) / max(int(y.sum()), 1), 4),
            "brier": round(float(np.mean((p - y) ** 2)), 5),
            "ece": round(_ece(y, p), 4),
            "t_hi": round(hi, 4), "t_lo": round(lo, 4),
        }
        t_hi.append(hi)
        t_lo.append(lo)

    vec = _vectorizer()
    Xall = vec.fit_transform(texts)
    clfs = [_fit(Xall, Y[:, j], seed) for j in range(len(labels))]
    return LabelModel(labels=labels, vectorizer=vec,
                      coef=np.vstack([c.coef_[0] for c in clfs]),
                      intercept=np.array([c.intercept_[0] for c in clfs]),
                      t_hi=np.array(t_hi), t_lo=np.array(t_lo), val_metrics=metrics)


def _fit(X, y, seed: int) -> LogisticRegression:
    clf = LogisticRegression(C=4.0, class_weight="balanced", solver="liblinear",
                             max_iter=2000, random_state=seed)
    return clf.fit(X, y)


def train_models(calls: list[dict], truths: list[dict], seed: int = 13) -> PerceptionModels:
    data = {"agent": ([], [], []), "customer": ([], [], [])}
    seen: set[tuple[str, str]] = set()
    for call, truth in zip(calls, truths):
        for turn, frags in zip(call["turns"], truth["turn_fragments"]):
            # train on each spoken fragment: one fragment = one intent
            for fr in frags:
                key = (turn["speaker"], normalize(fr["text"]))
                if key in seen:          # identical sentences add no information
                    continue
                seen.add(key)
                t, l, g = data[turn["speaker"]]
                t.append(fr["text"])
                l.append(fr["labels"])
                g.append(fr["group"])
    agent = train_label_model(*data["agent"], AGENT_LABELS, seed)
    customer = train_label_model(*data["customer"], CUSTOMER_LABELS, seed)
    meta = {"format": MODEL_FORMAT, "sklearn": sklearn.__version__, "seed": seed,
            "n_agent_utterances": len(data["agent"][0]),
            "n_customer_utterances": len(data["customer"][0])}
    return PerceptionModels(agent=agent, customer=customer, meta=meta)


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
@dataclass
class TurnSignals:
    idx: int
    speaker: str
    labels: frozenset          # confidently detected
    uncertain: frozenset       # in the review band
    probs: dict                # label -> probability (rounded)
    amounts: tuple = ()
    dates: tuple = ()
    pii: tuple = ()


_SENT = re.compile(r"(?<=[.?!])\s+")


def split_sentences(text: str) -> list[str]:
    """The whole turn plus each sentence of 3+ words (tiny fragments are too ambiguous)."""
    parts = [p.strip() for p in _SENT.split(text) if len(p.split()) >= 3]
    return [text] + parts if len(parts) > 1 else [text]


def perceive_batch(calls: list[Call], models: PerceptionModels) -> list[list[TurnSignals]]:
    """Vectorise all turns of many calls at once (much faster than per call)."""
    # Score every sentence AND the whole turn; a turn's score for a label is the
    # max over its pieces ("I'm an AI assistant. This call is recorded." holds
    # two separate intents).
    a_texts, c_texts, a_pos, c_pos = [], [], [], []
    for ci, call in enumerate(calls):
        for t in call.turns:
            texts, pos = (a_texts, a_pos) if t.speaker == "agent" else (c_texts, c_pos)
            for piece in split_sentences(t.text):
                texts.append(piece)
                pos.append((ci, t.idx))
    pa = models.agent.predict_proba(a_texts)
    pc = models.customer.predict_proba(c_texts)
    lookup: dict[tuple[int, int], tuple[LabelModel, np.ndarray]] = {}
    for model, probs, positions in ((models.agent, pa, a_pos), (models.customer, pc, c_pos)):
        for k, key in enumerate(positions):
            prev = lookup.get(key)
            lookup[key] = (model, probs[k] if prev is None else np.maximum(prev[1], probs[k]))

    out: list[list[TurnSignals]] = []
    for ci, call in enumerate(calls):
        sigs = []
        for t in call.turns:
            m, p = lookup[(ci, t.idx)]
            if not t.text.strip():
                p = np.zeros_like(p)            # silence carries no intent
            labels = frozenset(lab for j, lab in enumerate(m.labels) if p[j] >= m.t_hi[j])
            unc = frozenset(lab for j, lab in enumerate(m.labels) if m.t_lo[j] <= p[j] < m.t_hi[j])
            sig = TurnSignals(idx=t.idx, speaker=t.speaker, labels=labels, uncertain=unc,
                              probs={lab: round(float(p[j]), 4) for j, lab in enumerate(m.labels)})
            sig.amounts = tuple(extract_amounts(t.text))
            sig.dates = tuple(extract_dates(t.text))
            if t.speaker == "agent":
                sig.pii = tuple(extract_pii(t.text))
            sigs.append(sig)
        out.append(sigs)
    return out
