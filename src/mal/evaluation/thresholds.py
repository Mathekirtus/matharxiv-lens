"""Validation-only threshold selection and inference-time adjustment."""

from __future__ import annotations

from decimal import Decimal

import numpy as np

from .metrics import _arrays, _f1


def tune_thresholds(y_val, p_val, labels, grid=None) -> dict[str, float]:
    """Maximize each label's F1, preferring thresholds near 0.5, then smaller."""
    y, scores = _arrays(y_val, p_val, labels)
    candidates = np.arange(5, 96) / 100 if grid is None else list(grid)
    if not len(candidates) or not np.isfinite(candidates).all():
        raise ValueError("Expected a nonempty grid of finite thresholds")
    # Decimal distances keep symmetric choices like 0.45 and 0.55 tied.
    ordered = sorted(candidates, key=lambda t: (abs(Decimal(str(t)) - Decimal("0.5")), t))
    thresholds = np.asarray(ordered, dtype=float)
    result = {}
    for i, label in enumerate(labels):
        pred = scores[:, i, None] >= thresholds
        f1 = _f1(y[:, i, None].astype(bool), pred, axis=0)
        result[str(label)] = float(thresholds[np.argmax(f1)])
    return result


def apply_threshold_delta(thresholds: dict[str, float], delta: float) -> dict[str, float]:
    return {label: float(np.clip(t + delta, 0.05, 0.95)) for label, t in thresholds.items()}
