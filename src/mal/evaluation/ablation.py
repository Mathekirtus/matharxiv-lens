"""Exp-4 paired keep-minus-strip analysis for a single model family."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from mal.utils import write_json

from .metrics import _ap, _arrays, _bootstrap_indices, _f1, _row_mask, _threshold_vector

_METRICS = ("macro_ap", "micro_f1", "macro_f1")


def _variant(y, scores, thresholds, labels):
    _, scores = _arrays(y, scores, labels)
    return scores, scores >= _threshold_vector(thresholds, labels)


def _scores(y, variant, idx):
    scores, predicted = variant
    pred = predicted[idx]
    return np.array([
        _ap(y, scores[idx], "macro"),
        _f1(y, pred, axis=None),
        _f1(y, pred, axis=0).mean(),
    ], dtype=float)


def _differences(y, pairs, idx):
    target = y[idx]
    return np.array([
        _scores(target, keep, idx) - _scores(target, strip, idx)
        for keep, strip in pairs.values()
    ])


def _delta_row(values):
    return {f"delta_{key}": float(v) for key, v in zip(_METRICS, values)}


def _layer(y, pairs, idx, n_boot):
    layer = {"n": len(idx), "per_seed": [], "summary": {}}
    if not len(idx):
        return layer
    diffs = _differences(y, pairs, idx)
    layer["per_seed"] = [
        {"seed": seed, **_delta_row(row)} for seed, row in zip(pairs, diffs)
    ]
    # Resample papers jointly across variants, seeds and metrics. A bootstrap
    # draw estimates the same seed-mean paired difference as the point estimate.
    draws = [
        _differences(y, pairs, idx[sample]).mean(axis=0)
        for sample in _bootstrap_indices(len(idx), n_boot, seed=42)
    ]
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    for i, key in enumerate(_METRICS):
        layer["summary"][key] = {
            "mean_diff": float(diffs[:, i].mean()),
            "min_diff": float(diffs[:, i].min()),
            "max_diff": float(diffs[:, i].max()),
            "ci_low": float(low[i]),
            "ci_high": float(high[i]),
            "n_boot": int(n_boot),
        }
    return layer


def _class_deltas(y, pairs, idx, labels):
    def by_class(variant):
        scores, pred = variant
        return np.vstack((_ap(y[idx], scores[idx], None), _f1(y[idx], pred[idx], axis=0)))

    if not len(idx):
        return {label: {"delta_ap": None, "delta_f1": None} for label in labels}
    deltas = [by_class(keep) - by_class(strip) for keep, strip in pairs.values()]
    ap, f1 = np.mean(deltas, axis=0)
    return {
        label: {"delta_ap": float(ap[i]), "delta_f1": float(f1[i])}
        for i, label in enumerate(labels)
    }


def compute_latex_ablation(
    paired_runs, y_true, labels, latex_counts, untruncated_keep_mask,
    untruncated_strip_mask, n_boot=1000,
) -> dict:
    """Return l1/l2 paired rows and intervals, l3 density bins and class effects.

    Each run is (seed, keep_scores, keep_thresholds, strip_scores, strip_thresholds).
    All arrays must use identical paper and label order. Empty bins have null deltas.
    """
    y = np.asarray(y_true)
    pairs = {}
    for seed, keep, kt, strip, st in paired_runs:
        seed = int(seed)
        if seed in pairs:
            raise ValueError(f"Duplicate paired seed {seed}")
        pairs[seed] = _variant(y, keep, kt, labels), _variant(y, strip, st, labels)
    if not pairs:
        raise ValueError("Expected at least one paired run")
    y = y.astype(bool)
    counts = np.asarray(latex_counts)
    keep_mask = _row_mask(untruncated_keep_mask, len(y))
    strip_mask = _row_mask(untruncated_strip_mask, len(y))
    if counts.shape != (len(y),):
        raise ValueError("Expected one LaTeX count per paper")
    if not (np.isfinite(counts) & (counts >= 0) & (counts == np.floor(counts))).all():
        raise ValueError("LaTeX counts must be nonnegative integers")

    full = np.arange(len(y))
    both = np.flatnonzero(keep_mask & strip_mask)
    l2 = _layer(y, pairs, both, n_boot)
    l2.update(
        truncation_rate_keep=float((~keep_mask).mean()),
        truncation_rate_strip=float((~strip_mask).mean()),
        both_untruncated_n=len(both),
        both_untruncated_ratio=len(both) / len(y),
    )
    bins = {}
    groups = np.digitize(counts, [1, 4, 9])
    for i, name in enumerate(("none", "low", "mid", "high")):
        idx = np.flatnonzero(groups == i)
        if len(idx):
            delta = _delta_row(_differences(y, pairs, idx).mean(axis=0))
        else:
            delta = {f"delta_{key}": None for key in _METRICS}
        bins[name] = {
            "n": len(idx), **delta,
            "per_class_delta": _class_deltas(y, pairs, idx, labels),
        }
    return {
        "l1": _layer(y, pairs, full, n_boot),
        "l2": l2,
        "l3": bins,
        "per_class_delta": _class_deltas(y, pairs, full, labels),
    }


def save_latex_ablation_outputs(result, out_csv, out_json):
    """Export paired seed rows for L1/L2 and complete results for all layers."""
    path = Path(out_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["layer", "n", "seed", *(f"delta_{name}" for name in _METRICS)]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for layer in ("l1", "l2"):
            for row in result[layer]["per_seed"]:
                writer.writerow({"layer": layer, "n": result[layer]["n"], **row})
    write_json(out_json, result)
