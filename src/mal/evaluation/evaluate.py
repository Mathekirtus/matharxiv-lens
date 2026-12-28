"""Evaluate existing predictions and protect the frozen test evaluation audit."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import numpy as np

from mal.utils import SHANGHAI_TZ, now_iso, sha256_of, to_native

from .metrics import _row_mask, compute_metrics, per_class_metrics

_AUDIT = "test_eval_audit.json"


class AuditLockError(RuntimeError):
    """A frozen test evaluation already exists."""


def resolve_test_output_dir(summary_dir, force=False) -> Path:
    """Reserve an isolated directory for every forced run, even within one second."""
    root = Path(summary_dir)
    root.mkdir(parents=True, exist_ok=True)
    if not force:
        if (root / _AUDIT).exists():
            raise AuditLockError(f"Frozen test audit exists at {root / _AUDIT}")
        return root

    stamp = datetime.now(SHANGHAI_TZ).strftime("%Y%m%d-%H%M%S")
    base = root / f"test_eval_forced_{stamp}"
    path = base
    counter = 0
    while True:
        try:
            path.mkdir()
            return path
        except FileExistsError:
            counter += 1
            path = root / f"{base.name}_{counter:02d}"


def evaluate_predictions(
    y_true, y_score, thresholds, labels, primary_idx=None, cross_boundary_mask=None,
) -> dict:
    """Return flat full-set metrics plus per_class and optional strict_sensitivity."""
    result = compute_metrics(y_true, y_score, thresholds, labels, primary_idx)
    result["per_class"] = per_class_metrics(y_true, y_score, thresholds, labels)
    if cross_boundary_mask is not None:
        strict = ~_row_mask(cross_boundary_mask, len(y_true))
        subset = {}
        if strict.any():
            subset = compute_metrics(
                np.asarray(y_true)[strict], np.asarray(y_score)[strict], thresholds, labels,
            )
        result["strict_sensitivity"] = {
            "strict_n": int(strict.sum()),
            "strict_ratio": float(strict.mean()),
            **{f"strict_{k}": subset.get(k) for k in ("macro_ap", "micro_f1", "macro_f1")},
        }
    return result


def write_test_audit(
    summary_dir, *, run_ids, git_commit, git_tags, split_sha1, artifact_paths, force=False,
) -> Path:
    """Seal a run. For an already reserved directory, pass it with force=False."""
    path = resolve_test_output_dir(summary_dir, force) / _AUDIT
    paths = artifact_paths.values() if isinstance(artifact_paths, Mapping) else artifact_paths
    audit = {
        "created_at": now_iso(),
        "run_ids": list(run_ids),
        "git_commit": git_commit,
        "git_tags": list(git_tags),
        "split_sha1": split_sha1,
        "artifacts": {str(p): sha256_of(p) for p in paths},
    }
    payload = json.dumps(to_native(audit), ensure_ascii=False, indent=2)
    # Exclusive creation also protects against a second writer during hashing.
    try:
        with path.open("x", encoding="utf-8") as f:
            f.write(payload + "\n")
    except FileExistsError as exc:
        raise AuditLockError(f"Frozen test audit exists at {path}") from exc
    return path
