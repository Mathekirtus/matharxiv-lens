"""Shared model contract, inference and artifact metadata."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

from mal.data.clean import CleanResult, clean_text
from mal.utils import now_iso, to_native, write_json


class Classifier(Protocol):
    meta: dict
    labels: list[str]

    def predict_proba(self, texts: list[str]) -> np.ndarray: ...
    def embed(self, texts: list[str]) -> np.ndarray | sp.csr_matrix: ...
    def clean(self, text: str) -> CleanResult: ...


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def count_params_m(module: nn.Module) -> float:
    return sum(p.numel() for p in module.parameters()) / 1_000_000


def dir_size_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1_000_000


def save_meta_json(run_dir: Path, meta: dict) -> Path:
    return write_json(run_dir / "meta.json", meta)


class BaseClassifier:
    model_type: str

    def __init__(self, labels: list[str], text_variant: str, meta: dict | None):
        self.labels = list(labels)
        self.text_variant = text_variant
        self.meta = to_native({
            "format_version": "1.1",
            **(meta or {}),
            "model_type": self.model_type,
            "labels": self.labels,
            "text_variant": text_variant,
        })

    def clean(self, text: str) -> CleanResult:
        return clean_text(text, self.text_variant)

    def _save_meta(self, run_dir: Path, params_m: float) -> None:
        self.meta.setdefault("run_id", run_dir.name)
        self.meta.setdefault("created_at", now_iso())
        self.meta.update(params_m=params_m, weights_mb=dir_size_mb(run_dir / "weights"))
        self.meta = to_native(self.meta)
        save_meta_json(run_dir, self.meta)


class NeuralClassifier(BaseClassifier):
    """Share batching between raw text inference and fixed-sequence occlusion."""

    def __init__(
        self, model: nn.Module, labels: list[str], text_variant: str, max_len: int,
        device: str, batch_size: int, meta: dict | None,
    ):
        super().__init__(labels, text_variant, meta)
        if max_len <= 0 or batch_size <= 0:
            raise ValueError("max_len and batch_size must be positive")
        if model.classifier.out_features != len(labels):
            raise ValueError("Label count does not match the classification head")
        self.max_len = max_len
        self.meta["max_len"] = max_len
        self.device = resolve_device(device)
        self.batch_size = batch_size
        self.model = model.to(self.device).eval()

    def _tokenize(self, cleaned: list[str]) -> tuple[torch.Tensor, ...]:
        raise NotImplementedError

    def _text_batches(self, texts: list[str]) -> Iterable[tuple[torch.Tensor, ...]]:
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            yield self._tokenize([self.clean(t).text for t in batch])

    @torch.inference_mode()
    def _infer(
        self, batches: Iterable[tuple[torch.Tensor, ...]], *, embeddings: bool = False
    ) -> np.ndarray:
        self.model.eval()
        outputs = []
        for batch in batches:
            inputs = tuple(t.to(self.device) for t in batch)
            if embeddings:
                out = F.normalize(self.model.encode(*inputs).float(), dim=1)
            else:
                out = self.model(*inputs).float().sigmoid()
            outputs.append(out.cpu().numpy())
        if not outputs:
            dim = self.model.classifier.in_features if embeddings else len(self.labels)
            return np.empty((0, dim), dtype=np.float32)
        return np.concatenate(outputs)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self._infer(self._text_batches(texts))

    def embed(self, texts: list[str]) -> np.ndarray:
        return self._infer(self._text_batches(texts), embeddings=True)
