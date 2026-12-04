"""Sentence features from pre-trained word vectors (GloVe 50d, public domain).

Why: TF-IDF only knows words it saw in training. Word vectors carry meaning
learned from billions of words, so "jail" lands near "arrested" and
"supervisor" near "manager". Averaging them gives each utterance a small
dense "meaning" vector that helps the classifier generalise to new phrasings.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin

from .normalize import normalize

ASSET = Path(__file__).resolve().parent / "assets" / "glove50_top40k.npz"


class MeanEmbedding(BaseEstimator, TransformerMixin):
    """Mean- and max-pooled word vectors, L2-normalised, as a sparse block."""

    def __init__(self, weight: float = 1.0):
        self.weight = weight

    def fit(self, X, y=None):
        data = np.load(ASSET)
        self.index_ = {w: i for i, w in enumerate(data["words"].tolist())}
        self.vectors_ = data["vectors"].astype(np.float32)
        return self

    def transform(self, X):
        dim = self.vectors_.shape[1]
        out = np.zeros((len(X), 2 * dim), dtype=np.float32)
        for r, text in enumerate(X):
            ids = [self.index_[w] for w in normalize(text).split() if w in self.index_]
            if not ids:
                continue
            v = self.vectors_[ids]
            mean, mx = v.mean(axis=0), v.max(axis=0)
            out[r, :dim] = mean / (np.linalg.norm(mean) + 1e-8)
            out[r, dim:] = mx / (np.linalg.norm(mx) + 1e-8)
        return sparse.csr_matrix(out * self.weight)
