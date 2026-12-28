"""Training pipeline for Exp-1: Case-aware TF-IDF (lowercase=False) + OvR LogisticRegression."""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mal.config import project_root, resolve_project_path
from mal.data.build_dataset import (
    load_label_config,
    load_split,
    make_multihot_matrix,
    make_primary_indices,
)
from mal.data.clean import combine_title_abstract
from mal.evaluation.evaluate import evaluate_predictions
from mal.evaluation.thresholds import tune_thresholds
from mal.models.tfidf_lr import TfidfLrClassifier
from mal.utils import SHANGHAI_TZ, get_env_versions, get_git_commit, now_iso, read_json, write_json


def _prepare_texts(df) -> list[str]:
    return [
        combine_title_abstract(t, a)
        for t, a in zip(df["title"].tolist(), df["abstract"].tolist())
    ]


def train_tfidf_lr(
    cfg: dict[str, Any],
    *,
    seed: int = 42,
    smoke: bool = False,
    output_root: str | Path = "outputs/models",
) -> Path:
    """Train Exp-1 TF-IDF + LR, select C strictly on Val Macro-AP, tune Val thresholds, save run."""
    t0 = time.perf_counter()
    label_cfg = load_label_config()
    labels = list(label_cfg["labels"])
    variant = str(cfg["text_variant"])

    train_df = load_split("train")
    val_df = load_split("val")
    if smoke:
        train_df = train_df.iloc[:64].reset_index(drop=True)
        val_df = val_df.iloc[:64].reset_index(drop=True)

    train_texts = _prepare_texts(train_df)
    val_texts = _prepare_texts(val_df)
    y_train = make_multihot_matrix(train_df, labels)
    y_val = make_multihot_matrix(val_df, labels)
    val_primary = make_primary_indices(val_df, labels)

    vec_cfg = dict(cfg["vectorizer"])
    vec_cfg.pop("tokenizer", None)
    if smoke:
        vec_cfg["min_df"] = 1
    clf_cfg = dict(cfg["classifier"])
    c_grid = [float(c) for c in clf_cfg.get("C_grid", [1.0])]
    if smoke:
        c_grid = c_grid[:1]

    # Fit vectorizer ONCE on Train cleaned text (strictly Train-only IDF) so C-grid sweep is fast & exact
    base_clf = TfidfLrClassifier(
        labels=labels,
        text_variant=variant,
        vectorizer_kwargs=vec_cfg,
        classifier_kwargs={**clf_cfg, "C": c_grid[0], "random_state": seed},
    )
    train_clean = [base_clf.clean(t).text for t in train_texts]
    val_clean = [base_clf.clean(t).text for t in val_texts]
    X_train = base_clf.vectorizer.fit_transform(train_clean)
    X_val = base_clf.vectorizer.transform(val_clean)

    best_c = c_grid[0]
    best_ap = -1.0
    best_model: TfidfLrClassifier | None = None
    best_val_probs: np.ndarray | None = None
    grid_results: list[dict[str, float]] = []

    for c_val in c_grid:
        cand = TfidfLrClassifier(
            labels=labels,
            text_variant=variant,
            vectorizer_kwargs=vec_cfg,
            classifier_kwargs={**clf_cfg, "C": c_val, "random_state": seed},
        )
        # Share the already-fitted Train vectorizer
        cand.pipeline.steps[0] = ("vectorizer", base_clf.vectorizer)
        cand.classifier.fit(X_train, y_train)
        val_probs = cand.classifier.predict_proba(X_val).astype(np.float32, copy=False)
        if len(labels) == 1:
            val_probs = val_probs[:, -1:]
        # Tune thresholds temporarily only to log F1; select C strictly by Val Macro-AP!
        tmp_thr = tune_thresholds(y_val, val_probs, labels)
        val_eval = evaluate_predictions(y_val, val_probs, tmp_thr, labels, primary_idx=val_primary)
        ap = float(val_eval["macro_ap"])
        grid_results.append(
            {"C": c_val, "val_macro_ap": ap, "val_micro_f1": float(val_eval["micro_f1"]), "val_macro_f1": float(val_eval["macro_f1"])}
        )
        print(
            f"[exp1 tfidf {variant}] C={c_val:.2f} -> Val Macro-AP={ap:.4f}, "
            f"Micro-F1={val_eval['micro_f1']:.4f}, Macro-F1={val_eval['macro_f1']:.4f}",
            flush=True,
        )
        if ap > best_ap:
            best_ap = ap
            best_c = c_val
            best_model = cand
            best_val_probs = val_probs

    assert best_model is not None and best_val_probs is not None
    thresholds = tune_thresholds(y_val, best_val_probs, labels)
    val_eval = evaluate_predictions(
        y_val,
        best_val_probs,
        thresholds,
        labels,
        primary_idx=val_primary,
        cross_boundary_mask=val_df["cross_boundary_revision"].to_numpy(),
    )

    elapsed_min = (time.perf_counter() - t0) / 60.0
    stamp = datetime.now(SHANGHAI_TZ).strftime("%Y%m%d-%H%M%S")
    smoke_suffix = "_smoke" if smoke else ""
    run_id = f"{cfg['exp_id']}_tfidf_{variant}_s{seed}{smoke_suffix}_{stamp}"
    run_dir = resolve_project_path(output_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    split_sha1 = (resolve_project_path("data/processed/SPLITS_SHA1.txt")).read_text(encoding="utf-8").strip()
    raw_meta = read_json(resolve_project_path("data/processed/raw_snapshot_meta.json"))

    best_model.meta = {
        "format_version": "1.1",
        "run_id": run_id,
        "exp_id": str(cfg["exp_id"]),
        "model_type": "tfidf_lr",
        "base_model": f"tfidf_ovr_lr_C{best_c}",
        "text_variant": variant,
        "labels": labels,
        "thresholds": thresholds,
        "max_len": None,
        "seed": int(seed),
        "best_epoch": 1,
        "best_C": float(best_c),
        "c_grid_results": grid_results,
        "vocab_size": int(len(best_model.vectorizer.vocabulary_)),
        "train_time_min": round(elapsed_min, 3),
        "val_metrics": {
            "macro_ap": float(val_eval["macro_ap"]),
            "micro_f1": float(val_eval["micro_f1"]),
            "macro_f1": float(val_eval["macro_f1"]),
            "top1_primary": float(val_eval["top1_primary"]),
        },
        "split_sha1": split_sha1,
        "raw_snapshot_sha256": str(raw_meta.get("sha256", "")),
        "git_commit": get_git_commit(project_root()),
        "created_at": now_iso(),
        "versions": get_env_versions(),
        "is_smoke": bool(smoke),
    }
    best_model.save(run_dir)
    np.save(run_dir / "val_probs.npy", best_val_probs)
    write_json(run_dir / "metrics_val.json", val_eval)
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump({**cfg, "selected_C": best_c, "seed": seed, "smoke": smoke}, f, sort_keys=False)

    print(
        f"[exp1 tfidf {variant}] Saved {run_dir.name} | best_C={best_c} | "
        f"Val Macro-AP={val_eval['macro_ap']:.4f}, Micro-F1={val_eval['micro_f1']:.4f}, "
        f"Macro-F1={val_eval['macro_f1']:.4f} | weights={best_model.meta['weights_mb']:.2f} MB | "
        f"time={elapsed_min:.2f} min",
        flush=True,
    )
    return run_dir
