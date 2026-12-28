"""Dispatch local run artifacts by model type."""

from __future__ import annotations

from pathlib import Path

from mal.models.base import Classifier
from mal.utils import read_json


def load_classifier(run_dir: str | Path, device: str = "auto") -> Classifier:
    run_dir = Path(run_dir)
    model_type = read_json(run_dir / "meta.json")["model_type"]
    if model_type == "tfidf_lr":
        from mal.models.tfidf_lr import TfidfLrClassifier

        return TfidfLrClassifier.load(run_dir)
    if model_type == "textcnn":
        from mal.models.textcnn import TextCnnClassifier

        return TextCnnClassifier.load(run_dir, device=device)
    if model_type == "scibert":
        from mal.models.scibert import SciBertClassifier

        return SciBertClassifier.load(run_dir, device=device)
    raise ValueError(f"Unsupported model_type: {model_type!r}")
