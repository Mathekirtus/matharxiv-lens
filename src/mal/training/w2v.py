"""Train-only gensim Word2Vec trainer and embedding matrix builder for Exp-2 TextCNN."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from gensim.models import Word2Vec


def train_word2vec_embeddings(
    token_lists: Sequence[list[str]],
    vocab: dict[str, int],
    *,
    vector_size: int = 200,
    window: int = 5,
    min_count: int = 3,
    sg: int = 1,
    epochs: int = 10,
    seed: int = 42,
    workers: int = 8,
) -> tuple[np.ndarray, dict[str, float]]:
    """Train Skip-gram Word2Vec STRICTLY on Train tokens and align to `vocab`."""
    w2v = Word2Vec(
        sentences=token_lists,
        vector_size=int(vector_size),
        window=int(window),
        min_count=int(min_count),
        sg=int(sg),
        epochs=int(epochs),
        seed=int(seed),
        workers=int(workers),
    )

    rng = np.random.default_rng(int(seed))
    matrix = rng.normal(loc=0.0, scale=0.05, size=(len(vocab), int(vector_size))).astype(np.float32)
    matrix[0] = 0.0  # <pad> is always exact zero

    matched = 0
    for token, idx in vocab.items():
        if idx == 0:
            continue
        if token in w2v.wv:
            matrix[idx] = w2v.wv[token].astype(np.float32)
            matched += 1

    # Initialize <unk> (idx 1) as mean of matched vectors if available
    if matched > 0 and 1 < len(vocab):
        matched_vecs = np.asarray([w2v.wv[t] for t in vocab if t in w2v.wv], dtype=np.float32)
        matrix[1] = matched_vecs.mean(axis=0)

    stats = {
        "w2v_vocab_size": int(len(w2v.wv)),
        "vocab_size": int(len(vocab)),
        "matched_tokens": int(matched),
        "coverage_ratio": float(matched / max(len(vocab) - 2, 1)),
    }
    return matrix, stats
