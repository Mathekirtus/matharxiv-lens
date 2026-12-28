"""Multi-label evaluation on raw scores and pure threshold predictions."""

from __future__ import annotations

import warnings
from collections.abc import Mapping

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _arrays(y_true, y_score, labels):
    y, scores = np.asarray(y_true), np.asarray(y_score)
    if y.ndim != 2 or y.shape != scores.shape or not y.size or y.shape[1] != len(labels):
        raise ValueError("Expected nonempty [samples, labels] targets and matching scores")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Expected binary targets and finite scores")
    return y, scores


def _row_mask(values, n):
    mask = np.asarray(values)
    if mask.shape != (n,) or not np.isin(mask, [False, True]).all():
        raise ValueError("Expected one binary flag per paper")
    return mask.astype(bool)


def _threshold_vector(thresholds, labels):
    if isinstance(thresholds, Mapping):
        thresholds = [thresholds[label] for label in labels]
    values = np.asarray(thresholds, dtype=float)
    if values.ndim == 0:
        values = np.full(len(labels), values)
    if values.shape != (len(labels),) or not np.isfinite(values).all():
        raise ValueError("Expected one finite threshold per label")
    return values


def _ap(y, scores, average):
    # Resamples and small density bins can lack positives. Keep sklearn's
    # zero contribution for those columns, including them in the macro mean.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="No positive class found", category=UserWarning)
        return average_precision_score(y, scores, average=average)


def _ratio(num, denom):
    return np.divide(num, denom, out=np.zeros_like(denom, dtype=float), where=denom != 0)


def _f1(y, predicted, axis):
    tp = np.count_nonzero(y & predicted, axis=axis)
    total = np.count_nonzero(y, axis=axis) + np.count_nonzero(predicted, axis=axis)
    return _ratio(2 * tp, total)


def compute_metrics(y_true, y_score, thresholds, labels, primary_idx=None) -> dict:
    """Measure label sets as-is. Top-k rankings never modify predicted sets."""
    y, scores = _arrays(y_true, y_score, labels)
    predicted = scores >= _threshold_vector(thresholds, labels)
    target = y.astype(bool)
    single = np.any(y.min(axis=0) == y.max(axis=0))
    result = {
        "macro_ap": float(_ap(y, scores, "macro")),
        "micro_ap": float(_ap(y, scores, "micro")),
        "macro_auc": float("nan") if single else float(roc_auc_score(y, scores, average="macro")),
        "micro_f1": float(_f1(target, predicted, axis=None)),
        "macro_f1": float(_f1(target, predicted, axis=0).mean()),
        "samples_f1": float(_f1(target, predicted, axis=1).mean()),
        "hamming_loss": float(np.mean(y != predicted)),
        "subset_acc": float(np.all(y == predicted, axis=1).mean()),
        "empty_pred_rate": float((~predicted.any(axis=1)).mean()),
    }
    if primary_idx is not None:
        primary = np.asarray(primary_idx)
        if primary.shape != (len(y),) or not np.isin(primary, np.arange(len(labels))).all():
            raise ValueError("Expected one valid primary index per sample")
        top = np.argsort(-scores.astype(float), axis=1, kind="stable")[:, :3]
        result["top1_primary"] = float((top[:, 0] == primary).mean())
        result["top3_primary"] = float((top == primary[:, None]).any(axis=1).mean())
    return result


def per_class_metrics(y_true, y_score, thresholds, labels) -> list[dict]:
    y, scores = _arrays(y_true, y_score, labels)
    values = _threshold_vector(thresholds, labels)
    predicted = scores >= values
    ap = np.atleast_1d(_ap(y, scores, None))
    tp = (y.astype(bool) & predicted).sum(axis=0)
    support, count = np.count_nonzero(y, axis=0), predicted.sum(axis=0)
    precision, recall = _ratio(tp, count), _ratio(tp, support)
    f1 = _ratio(2 * tp, support + count)
    return [
        {
            "label": str(label),
            "ap": float(ap[i]),
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
            "pred_count": int(count[i]),
            "threshold": float(values[i]),
        }
        for i, label in enumerate(labels)
    ]


def _bootstrap_indices(n, n_boot, seed):
    if n < 1 or n_boot < 1:
        raise ValueError("Expected positive sample and bootstrap counts")
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield rng.integers(n, size=n)


def paired_bootstrap_ci(y_true, score_a, score_b, metric_fn, n_boot=1000, seed=42) -> dict:
    """Bootstrap the mean and percentile 95% interval of paired A minus B scores."""
    y, a, b = map(np.asarray, (y_true, score_a, score_b))
    if len(y) != len(a) or a.shape != b.shape:
        raise ValueError("Paired scores must align with the same target rows")
    diffs = []
    for idx in _bootstrap_indices(len(y), n_boot, seed):
        target = y[idx]
        diffs.append(float(metric_fn(target, a[idx])) - float(metric_fn(target, b[idx])))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {
        "mean_diff": float(np.mean(diffs)), "ci_low": float(low),
        "ci_high": float(high), "n_boot": int(n_boot),
    }


def _precision_at_k(results, k, match):
    if k < 1:
        raise ValueError("k must be positive")
    top = results[:k]
    return float(sum(match(row) for row in top) / len(top)) if len(top) else 0.0


def label_precision_at_k(query_labels, retrieved_labels_list, k=5) -> float:
    """Fraction of available top-k results sharing a query label."""
    query = set(query_labels)
    return _precision_at_k(retrieved_labels_list, k, lambda labels: not query.isdisjoint(labels))


def primary_precision_at_k(query_primary, retrieved_primary_list, k=5) -> float:
    return _precision_at_k(retrieved_primary_list, k, lambda label: label == query_primary)
