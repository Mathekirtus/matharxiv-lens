"""Exact cosine search shared by the production indices and offline evaluation."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

Matrix = np.ndarray | sparse.csr_matrix


def normalized_rows(vectors: Matrix) -> Matrix:
    """Use float32 even for fp16 storage. Zero vectors retain zero similarity."""
    if sparse.issparse(vectors):
        return normalize(sparse.csr_matrix(vectors, dtype=np.float32), norm="l2")
    rows = np.array(vectors, dtype=np.float32, copy=True, order="C")
    if rows.ndim == 1:
        rows = rows[None, :]
    # Normalize in place on the working copy, including tiny nonzero PCA scores.
    norms = np.sqrt(np.einsum("ij,ij->i", rows, rows))
    norms[norms == 0] = 1
    rows /= norms[:, None]
    return rows


def cosine_rows(
    library: Matrix, queries: Matrix, *, normalized_library: bool = False,
) -> Iterator[np.ndarray]:
    """Bound the score matrix to 128 queries, keeping sparse features sparse."""
    if not normalized_library or library.dtype == np.float16:
        library = normalized_rows(library)
    queries = normalized_rows(queries)
    if queries.shape[1] != library.shape[1]:
        raise ValueError("Query and library dimensions differ")
    for start in range(0, queries.shape[0], 128):
        scores = queries[start:start + 128] @ library.T
        if sparse.issparse(scores):
            scores = scores.toarray()
        yield from np.clip(scores, -1.0, 1.0, out=scores)


def top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Break ties at the cutoff in library order, including all-zero queries."""
    if k <= 0:
        return np.empty(0, dtype=np.intp)
    if k >= len(scores):
        return np.argsort(-scores, kind="stable")
    cutoff = np.partition(scores, -k)[-k]
    above = np.flatnonzero(scores > cutoff)
    tied = np.flatnonzero(scores == cutoff)[:k - len(above)]
    return np.concatenate((above[np.argsort(-scores[above], kind="stable")], tied))


def cosine_search(
    library: Matrix, vec: Matrix, lib_df: pd.DataFrame, top_k: int = 5,
    exclude_arxiv_id: str | None = None, *, normalized_library: bool = False,
) -> list[dict]:
    """Return the exact top matches for one query, with the public similar schema."""
    if library.shape[0] != len(lib_df):
        raise ValueError("Expected one metadata row per library vector")
    if vec.ndim == 2 and vec.shape[0] != 1:
        raise ValueError("Expected a single query vector")
    if top_k <= 0 or lib_df.empty:
        return []
    scores = next(cosine_rows(library, vec, normalized_library=normalized_library))
    if exclude_arxiv_id is not None:
        excluded = lib_df["arxiv_id"].to_numpy() == exclude_arxiv_id
        scores[excluded] = -np.inf
        top_k = min(top_k, len(scores) - int(excluded.sum()))

    results = []
    for i in top_indices(scores, top_k):
        row = lib_df.iloc[i]
        aid = str(row.arxiv_id)
        results.append({
            "arxiv_id": aid, "title": str(row.title), "year": int(row.year),
            "labels": list(map(str, row.labels)), "score": float(scores[i]),
            "url": f"https://arxiv.org/abs/{aid}", "split": str(row.split),
        })
    return results
