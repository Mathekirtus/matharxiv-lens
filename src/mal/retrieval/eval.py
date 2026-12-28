"""Offline precision comparisons and deterministic Test examples for human review."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

from mal.data.clean import combine_title_abstract
from mal.evaluation.metrics import label_precision_at_k, primary_precision_at_k
from mal.retrieval.index import RetrievalIndex, SciBertPcaIndex, training_mask
from mal.retrieval.search import cosine_rows, top_indices
from mal.utils import write_json


def evaluate_retrieval_method(
    name, lib_vectors, query_vectors, lib_labels, query_labels, lib_primaries, query_primaries,
    k=5, is_random=False, seed=42,
) -> dict:
    """Mean precision across queries. Random draws distinct papers per query."""
    lib_labels, query_labels = list(lib_labels), list(query_labels)
    lib_primaries, query_primaries = list(lib_primaries), list(query_primaries)
    n, m = len(lib_labels), len(query_labels)
    if k < 1 or not n or not m:
        raise ValueError("Expected positive k and nonempty library and queries")
    if len(lib_primaries) != n or len(query_primaries) != m:
        raise ValueError("Labels and primary classes must align")
    if is_random:
        rng = np.random.default_rng(seed)
        rankings = (rng.choice(n, min(k, n), replace=False) for _ in range(m))
    else:
        if lib_vectors.shape[0] != n or query_vectors.shape[0] != m:
            raise ValueError("Expected one vector per label set")
        rankings = (top_indices(row, k) for row in cosine_rows(lib_vectors, query_vectors))

    label_scores = []
    primary_scores = []
    for i, hits in enumerate(rankings):
        label_scores.append(label_precision_at_k(
            query_labels[i], [lib_labels[j] for j in hits], k,
        ))
        primary_scores.append(primary_precision_at_k(
            query_primaries[i], [lib_primaries[j] for j in hits], k,
        ))
    return {
        "name": name, "k": k, "label_p_at_k": float(np.mean(label_scores)),
        "primary_p_at_k": float(np.mean(primary_scores)),
    }


def evaluate_six_baselines(
    lib_df: pd.DataFrame, query_df: pd.DataFrame,
    tfidf_lib: csr_matrix, tfidf_query: csr_matrix,
    textcnn_lib: np.ndarray, textcnn_query: np.ndarray,
    scibert_lib: np.ndarray, scibert_query: np.ndarray,
    *, train_mask=None, k: int = 5, seed: int = 42,
) -> list[dict]:
    """Supply each classifier's embeddings in the same row order as the two frames."""
    train = training_mask(lib_df, train_mask)
    if not lib_df["split"].isin(["train", "val"]).all():
        raise ValueError("Only train and val papers may enter the library")

    def evaluate(name, library, queries, *, random=False):
        return evaluate_retrieval_method(
            name, library, queries, lib_df.labels, query_df.labels,
            lib_df.primary, query_df.primary, k=k, is_random=random, seed=seed,
        )

    results = [
        evaluate("Random", None, None, random=True),
        evaluate("Sparse TF-IDF", tfidf_lib, tfidf_query),
    ]
    # The large SVD basis lives only for this offline comparison.
    dim = min(256, int(train.sum()), tfidf_lib.shape[1])
    svd = TruncatedSVD(n_components=dim, random_state=seed).fit(tfidf_lib[train])
    results.append(evaluate(
        "TF-IDF + SVD(256)", svd.transform(tfidf_lib), svd.transform(tfidf_query),
    ))
    del svd
    results.append(evaluate("TextCNN", textcnn_lib, textcnn_query))
    results.append(evaluate("SciBERT (768d)", scibert_lib, scibert_query))
    index = SciBertPcaIndex().fit(scibert_lib, lib_df, train_mask=train)
    results.append(evaluate(
        "SciBERT + PCA(256, fp16)", index.vectors_fp16, index.project(scibert_query),
    ))
    return results


def export_retrieval_spotcheck(
    index: RetrievalIndex, query_df: pd.DataFrame, out_path: str | Path,
    n_queries: int = 20, top_k: int = 5, seed: int = 2026,
) -> list[dict]:
    """Write JSON, sampling each Test primary once before taking second examples."""
    if n_queries < 1 or top_k < 1:
        raise ValueError("n_queries and top_k must be positive")
    test = query_df.loc[query_df["split"] == "test"]
    if test.empty:
        raise ValueError("Expected Test queries")
    shuffled = test.sort_values("arxiv_id").sample(frac=1, random_state=seed)
    rounds = shuffled.groupby("primary").cumcount().to_numpy()
    selected = shuffled.iloc[np.argsort(rounds, kind="stable")[:n_queries]]
    primaries = dict(zip(index.lib_df.arxiv_id, index.lib_df.primary))
    records = []
    for row in selected.itertuples(index=False):
        labels = list(map(str, row.labels))
        text = combine_title_abstract(row.title, row.abstract)
        hits = index.query_text(text, top_k=top_k, exclude_arxiv_id=row.arxiv_id)
        for hit in hits:
            primary = str(primaries[hit["arxiv_id"]])
            hit.update(
                primary=primary, label_match=not set(labels).isdisjoint(hit["labels"]),
                primary_match=primary == row.primary,
            )
        records.append({
            "arxiv_id": str(row.arxiv_id), "title": str(row.title),
            "primary": str(row.primary), "labels": labels, "retrieved": hits,
        })
    write_json(out_path, records)
    return records
