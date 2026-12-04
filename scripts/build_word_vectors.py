"""Build the small word-vector asset shipped in src/voiceguard/assets/.

Source: GloVe 6B 50d (Wikipedia 2014 + Gigaword 5), Stanford NLP,
released under the Open Data Commons Public Domain Dedication and License
(PDDL 1.0), so redistribution is allowed.
Download: https://github.com/RaRe-Technologies/gensim-data/releases/download/
          glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz

We keep the 40,000 most frequent words (the file is frequency ordered) and
store them as float16: ~4 MB instead of 170 MB. Re-run with:
    python scripts/build_word_vectors.py glove-wiki-gigaword-50.gz
"""
import gzip
import sys

import numpy as np

TOP = 40_000
src = sys.argv[1]
words, vecs = [], []
with gzip.open(src, "rt", encoding="utf-8") as f:
    next(f)  # header: "400000 50"
    for line in f:
        parts = line.rstrip().split(" ")
        w = parts[0]
        if not w.isalpha():
            continue
        words.append(w)
        vecs.append(np.asarray(parts[1:], dtype=np.float32))
        if len(words) >= TOP:
            break
np.savez_compressed("src/voiceguard/assets/glove50_top40k.npz",
                    words=np.array(words), vectors=np.vstack(vecs).astype(np.float16))
print("saved", len(words), "words")
