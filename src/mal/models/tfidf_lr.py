"""Case-aware TF-IDF and independent logistic regression classifiers."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from mal.data.tokenize import tokenize
from mal.models.base import BaseClassifier
from mal.utils import read_json


class TfidfLrClassifier(BaseClassifier):
    model_type = "tfidf_lr"

    def __init__(
        self, labels: list[str], text_variant: str = "keep", *,
        vectorizer_kwargs: dict | None = None, classifier_kwargs: dict | None = None,
        meta: dict | None = None,
    ):
        super().__init__(labels, text_variant, meta)
        options = dict(vectorizer_kwargs or {})
        options.update(
            analyzer="word", preprocessor=None, tokenizer=tokenize, token_pattern=None,
            lowercase=False, norm="l2", dtype=np.float32,
        )
        if "ngram_range" in options:
            options["ngram_range"] = tuple(options["ngram_range"])
        lr = {"max_iter": 1000, **(classifier_kwargs or {})}
        # The training loop selects a single C from the experiment grid.
        lr.pop("type", None)
        lr.pop("C_grid", None)
        lr.update(solver="liblinear", class_weight="balanced")
        self.pipeline = Pipeline([
            ("vectorizer", TfidfVectorizer(**options)),
            ("classifier", OneVsRestClassifier(LogisticRegression(**lr))),
        ])

    @property
    def vectorizer(self) -> TfidfVectorizer:
        return self.pipeline.named_steps["vectorizer"]

    @property
    def classifier(self) -> OneVsRestClassifier:
        return self.pipeline.named_steps["classifier"]

    def fit(self, texts: list[str], y: np.ndarray) -> TfidfLrClassifier:
        if np.shape(y) != (len(texts), len(self.labels)):
            raise ValueError("Expected a multi-label target matrix of shape [N, C]")
        self.pipeline.fit([self.clean(t).text for t in texts], y)
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, len(self.labels)), dtype=np.float32)
        scores = self.classifier.predict_proba(self.embed(texts))
        # sklearn treats a single column as binary and returns both class scores.
        if len(self.labels) == 1:
            scores = scores[:, -1:]
        return scores.astype(np.float32, copy=False)

    def embed(self, texts: list[str]) -> sp.csr_matrix:
        if not texts:
            return sp.csr_matrix((0, len(self.vectorizer.vocabulary_)), dtype=np.float32)
        features = self.vectorizer.transform([self.clean(t).text for t in texts])
        return sp.csr_matrix(features, dtype=np.float32)

    def save(self, run_dir: str | Path) -> None:
        run_dir = Path(run_dir)
        weights = run_dir / "weights"
        weights.mkdir(parents=True, exist_ok=True)
        # Constant labels have no learned coefficients.
        params = sum(
            est.coef_.size + est.intercept_.size
            for est in self.classifier.estimators_ if hasattr(est, "coef_")
        )
        joblib.dump(self.pipeline, weights / "model.joblib")
        self._save_meta(run_dir, params / 1_000_000)

    @classmethod
    def load(cls, run_dir: str | Path) -> TfidfLrClassifier:
        run_dir = Path(run_dir)
        meta = read_json(run_dir / "meta.json")
        result = cls(meta["labels"], meta["text_variant"], meta=meta)
        result.pipeline = joblib.load(run_dir / "weights" / "model.joblib")
        return result
