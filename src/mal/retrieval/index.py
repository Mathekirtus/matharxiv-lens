"""Train-only PCA and lossless sparse retrieval indices for the Train + Val library."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Self

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA

from mal.retrieval.search import Matrix, cosine_search, normalized_rows

if TYPE_CHECKING:
    from mal.models.base import Classifier

_COLUMNS = ["arxiv_id", "title", "year", "split", "primary", "labels"]


def _library(lib_df: pd.DataFrame, vectors: Matrix) -> pd.DataFrame:
    if vectors.ndim != 2 or len(lib_df) != vectors.shape[0] or lib_df.empty:
        raise ValueError("Expected one vector per paper in a nonempty library")
    if not lib_df["split"].isin(["train", "val"]).all():
        raise ValueError("Only train and val papers may enter the library")
    return lib_df[_COLUMNS].reset_index(drop=True)


def training_mask(lib_df: pd.DataFrame, train_mask=None, train_df=None) -> np.ndarray:
    """Select training rows positionally, checking any explicit selection against split."""
    train = lib_df["split"].eq("train").to_numpy(dtype=bool)
    if train_df is not None:
        if train_mask is not None:
            raise ValueError("Specify either train_mask or train_df")
        train_mask = lib_df["arxiv_id"].isin(train_df["arxiv_id"])
    if train_mask is not None:
        selected = np.asarray(train_mask, dtype=bool)
        if selected.shape != train.shape or (selected & ~train).any():
            raise ValueError("train_mask must select only train rows")
        train = selected
    if not train.any():
        raise ValueError("At least one train row is required")
    return train


class RetrievalIndex:
    index_id: str
    lib_df: pd.DataFrame
    vectors: Matrix

    def __init__(self, clf: Classifier | None = None):
        self.clf = clf

    def bind_classifier(self, clf: Classifier) -> Self:
        self.clf = clf
        return self

    def query_text(
        self, text: str, top_k: int = 5, exclude_arxiv_id: str | None = None,
    ) -> list[dict]:
        if self.clf is None:
            raise ValueError("Call bind_classifier before querying text")
        return self.query_vector(self.clf.embed([text]), top_k, exclude_arxiv_id)

    def query_vector(
        self, vec: Matrix, top_k: int = 5, exclude_arxiv_id: str | None = None,
    ) -> list[dict]:
        return cosine_search(
            self.vectors, vec, self.lib_df, top_k, exclude_arxiv_id, normalized_library=True,
        )

    def _arrays(self) -> dict:
        raise NotImplementedError

    def _restore(self, arrays) -> None:
        raise NotImplementedError

    def save(self, path: str | Path) -> Path:
        """Accept an explicit NPZ path or an output directory."""
        path = Path(path)
        if path.suffix.lower() != ".npz":
            path = path / f"index_{self.index_id}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        df = self.lib_df
        with path.open("wb") as stream:
            np.savez_compressed(
                stream, index_id=self.index_id,
                arxiv_ids=df.arxiv_id.to_numpy(dtype=str), titles=df.title.to_numpy(dtype=str),
                years=df.year.to_numpy(dtype=np.int32), splits=df.split.to_numpy(dtype=str),
                primaries=df.primary.to_numpy(dtype=str),
                labels_json=np.array([json.dumps(list(map(str, labels))) for labels in df.labels]),
                **self._arrays(),
            )
        return path

    @classmethod
    def load(cls, path: str | Path, clf: Classifier | None = None) -> Self:
        path = Path(path)
        if path.is_dir():
            path = path / f"index_{cls.index_id}.npz"
        index = load_retrieval_index(path, clf)
        if not isinstance(index, cls):
            raise ValueError(f"Expected {cls.index_id}, got {index.index_id}")
        return index


class SciBertPcaIndex(RetrievalIndex):
    index_id = "scibert_pca256"

    def fit(
        self, lib_vectors: np.ndarray, lib_df: pd.DataFrame, train_mask=None, *, train_df=None,
    ) -> Self:
        """Input is the classifier's original embedding matrix in library order."""
        vectors = np.asarray(lib_vectors, dtype=np.float32)
        self.lib_df = _library(lib_df, vectors)
        train = training_mask(self.lib_df, train_mask, train_df)
        k = min(256, int(train.sum()), vectors.shape[1])
        pca = PCA(n_components=k, random_state=42).fit(vectors[train])
        self.pca_mean = pca.mean_
        self.pca_components = np.ascontiguousarray(pca.components_)
        projected = self.project(vectors)
        self.coords_2d = np.zeros((len(vectors), 2), dtype=np.float32)
        self.coords_2d[:, :min(k, 2)] = projected[:, :2]
        self.vectors_fp16 = normalized_rows(projected).astype(np.float16)
        return self

    @property
    def vectors(self) -> np.ndarray:
        return self.vectors_fp16

    def project(self, vec: np.ndarray) -> np.ndarray:
        """Unnormalized principal coordinates for a vector or matrix."""
        return (np.asarray(vec, dtype=np.float32) - self.pca_mean) @ self.pca_components.T

    def project_2d(self, vec: np.ndarray) -> tuple[float, float]:
        coords = self.project(vec).reshape(self.pca_components.shape[0])
        return float(coords[0]), float(coords[1]) if len(coords) > 1 else 0.0

    def query_vector(
        self, vec: np.ndarray, top_k: int = 5, exclude_arxiv_id: str | None = None,
    ) -> list[dict]:
        return super().query_vector(self.project(vec), top_k, exclude_arxiv_id)

    def _arrays(self) -> dict:
        return dict(
            vectors_fp16=self.vectors_fp16, coords_2d=self.coords_2d,
            pca_mean=self.pca_mean, pca_components=self.pca_components,
        )

    def _restore(self, arrays) -> None:
        self.vectors_fp16 = arrays["vectors_fp16"]
        self.coords_2d = arrays["coords_2d"]
        self.pca_mean = arrays["pca_mean"]
        self.pca_components = arrays["pca_components"]


class TfidfSparseIndex(RetrievalIndex):
    index_id = "tfidf_sparse"

    def fit(self, lib_vectors: csr_matrix, lib_df: pd.DataFrame) -> Self:
        self.lib_df = _library(lib_df, lib_vectors)
        self.vectors = normalized_rows(csr_matrix(lib_vectors, dtype=np.float32))
        return self

    def _arrays(self) -> dict:
        mat = self.vectors
        return dict(data=mat.data, indices=mat.indices, indptr=mat.indptr, shape=mat.shape)

    def _restore(self, arrays) -> None:
        self.vectors = csr_matrix(
            (arrays["data"], arrays["indices"], arrays["indptr"]), shape=tuple(arrays["shape"]),
        )


def load_retrieval_index(path: str | Path, clf: Classifier | None = None) -> RetrievalIndex:
    """Dispatch by stored index ID, independent of file name. Never unpickle data."""
    types = {cls.index_id: cls for cls in (SciBertPcaIndex, TfidfSparseIndex)}
    with np.load(path, allow_pickle=False) as arrays:
        index_id = str(arrays["index_id"].item())
        if index_id not in types:
            raise ValueError(f"Unknown retrieval index: {index_id}")
        index = types[index_id](clf=clf)
        index._restore(arrays)
        df = pd.DataFrame({
            "arxiv_id": arrays["arxiv_ids"], "title": arrays["titles"], "year": arrays["years"],
            "split": arrays["splits"], "primary": arrays["primaries"],
            "labels": [json.loads(row) for row in arrays["labels_json"]],
        })
        index.lib_df = _library(df, index.vectors)
        return index
