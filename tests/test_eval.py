"""G0 evaluation tests. No trained weights, data splits or GPU required."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as sk

from mal.evaluation.ablation import compute_latex_ablation, save_latex_ablation_outputs
from mal.evaluation.evaluate import (
    AuditLockError,
    evaluate_predictions,
    resolve_test_output_dir,
    write_test_audit,
)
from mal.evaluation.latency import measure_latency
from mal.evaluation.metrics import (
    compute_metrics,
    label_precision_at_k,
    paired_bootstrap_ci,
    per_class_metrics,
    primary_precision_at_k,
)
from mal.evaluation.summarize import summarize
from mal.evaluation.thresholds import apply_threshold_delta, tune_thresholds
from mal.utils import read_json, write_json


def test_classification_matches_sklearn_without_top1_fallback():
    y = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    scores = np.array([
        [.41, .12, .13, .14], [.5, .6, .1, .2], [.8, .6, .2, .4], [.2, .4, .1, .9],
    ])
    labels = list("abcd")
    # Deliberately reverse mapping order. Row 0 has a correct top-1 but no prediction.
    thr = {"d": .7, "c": .5, "b": .6, "a": .5}
    pred = scores >= [.5, .6, .5, .7]
    result = compute_metrics(y, scores, thr, labels, primary_idx=[0, 0, 2, 3])
    assert all(type(v) is float for v in result.values())
    assert result["macro_ap"] == sk.average_precision_score(y, scores, average="macro")
    assert result["micro_ap"] == sk.average_precision_score(y, scores, average="micro")
    assert result["macro_auc"] == sk.roc_auc_score(y, scores, average="macro")
    for avg in ("micro", "macro", "samples"):
        assert result[f"{avg}_f1"] == pytest.approx(sk.f1_score(y, pred, average=avg))
    assert result["hamming_loss"] == sk.hamming_loss(y, pred)
    assert result["subset_acc"] == sk.accuracy_score(y, pred)
    assert result["empty_pred_rate"] == .25
    assert result["top1_primary"] == .5
    assert result["top3_primary"] == .75
    rows = per_class_metrics(y, scores, thr, labels)
    assert [r["label"] for r in rows] == labels
    assert rows[0] == {
        "label": "a", "ap": sk.average_precision_score(y[:, 0], scores[:, 0]),
        "precision": .5, "recall": .5, "f1": .5, "support": 2, "pred_count": 2, "threshold": .5,
    }
    assert rows[2]["pred_count"] == rows[2]["f1"] == rows[2]["precision"] == 0
    json.dumps(rows, allow_nan=False)


def test_single_outcome_auc_and_all_empty_predictions():
    y = [[1, 1], [1, 0]]
    result = compute_metrics(y, [[.3, .2], [.4, .1]], [.5, .5], ["a", "b"])
    assert np.isnan(result["macro_auc"])
    assert result["empty_pred_rate"] == 1
    assert result["micro_f1"] == result["macro_f1"] == result["samples_f1"] == 0
    assert result["subset_acc"] == 0
    assert result["hamming_loss"] == .75
    assert "top1_primary" not in result and "top3_primary" not in result


def test_tune_thresholds_exhaustive_and_ties():
    y = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]])
    scores = np.array([[.35, .66, .9], [.34, .67, .4], [.6, .8, .1]])
    assert tune_thresholds(y, scores, list("abc")) == {"a": .35, "b": .67, "c": .5}
    # Decimal ties must favor 0.3 despite asymmetric binary rounding.
    assert tune_thresholds([[1], [0]], [[.9], [.1]], ["a"], [.7, .3, .2]) == {"a": .3}
    assert tune_thresholds([[1], [0]], [[.95], [.94]], ["a"]) == {"a": .95}
    assert tune_thresholds([[1], [0]], [[.05], [.04]], ["a"]) == {"a": .05}


def test_threshold_delta_clipping_and_monotonicity():
    t = {"a": .1, "b": .9, "c": .5}
    lo, hi = apply_threshold_delta(t, -.2), apply_threshold_delta(t, .2)
    assert lo == {"a": .05, "b": .7, "c": .3}
    assert hi == pytest.approx({"a": .3, "b": .95, "c": .7})
    assert t == {"a": .1, "b": .9, "c": .5}
    assert all(lo[k] <= t[k] <= hi[k] for k in t)


def test_retrieval_precision_at_k():
    papers = [["a", "b"], ["c"], ["d", "a"], ["b"], ["x"], ["a"]]
    assert label_precision_at_k(["a", "b"], papers) == 3 / 5
    assert label_precision_at_k(["a", "b"], papers, 3) == 2 / 3
    assert primary_precision_at_k("a", ["a", "c", "d", "a", "b", "a"]) == 2 / 5
    assert primary_precision_at_k("a", []) == 0
    with pytest.raises(ValueError):
        label_precision_at_k(["a"], papers, k=0)


def test_bootstrap_matches_explicit_paired_resampling():
    y = np.array([0, 1, 1, 0])
    a = np.array([.1, .5, .8, .3])
    b = np.array([.4, .2, .6, .4])

    def mse(target, score):
        return np.mean((target - score) ** 2)

    idx = np.random.default_rng(17).integers(len(y), size=(80, len(y)))
    differences = ((y - a) ** 2 - (y - b) ** 2)[idx].mean(axis=1)
    result = paired_bootstrap_ci(y, a, b, mse, n_boot=80, seed=17)
    assert result == pytest.approx({
        "mean_diff": differences.mean(), "ci_low": np.percentile(differences, 2.5),
        "ci_high": np.percentile(differences, 97.5), "n_boot": 80,
    })
    same = paired_bootstrap_ci(y, a, a, mse, n_boot=10)
    assert same["mean_diff"] == same["ci_low"] == same["ci_high"] == 0


def test_latex_ablation_layers_and_exports(tmp_path):
    y = np.tile(np.eye(2, dtype=int), (4, 1))
    good = .2 + y * .6
    bad = 1 - good
    # Seed 7 ties on the common untruncated subset, seed 9 differs only by thresholds.
    bad[:4] = good[:4]
    runs = [(7, good, .5, bad, .5), (9, good, {"a": .5, "b": .5}, good, [.9, .9])]
    result = compute_latex_ablation(
        runs, y, ["a", "b"], [0, 0, 1, 3, 4, 8, 9, 10],
        [1, 1, 1, 1, 0, 0, 1, 0], [1, 1, 1, 1, 1, 1, 0, 0], n_boot=12,
    )
    l1, l2, bins = result["l1"], result["l2"], result["l3"]
    assert l1["n"] == 8
    assert [r["seed"] for r in l1["per_seed"]] == [7, 9]
    assert l1["per_seed"][0]["delta_macro_ap"] == pytest.approx(
        1 - sk.average_precision_score(y, bad, average="macro")
    )
    assert l1["per_seed"][1]["delta_macro_ap"] == 0
    for key in ("macro_f1", "micro_f1"):
        stats = l1["summary"][key]
        assert (stats["min_diff"], stats["mean_diff"], stats["max_diff"]) == (.5, .75, 1)
        assert stats["ci_low"] <= stats["ci_high"] and stats["n_boot"] == 12
    assert l2["truncation_rate_keep"] == 3 / 8
    assert l2["truncation_rate_strip"] == 2 / 8
    assert l2["both_untruncated_n"] == 4 and l2["both_untruncated_ratio"] == .5
    assert l2["per_seed"][0]["delta_micro_f1"] == 0
    assert l2["summary"]["micro_f1"]["ci_low"] == l2["summary"]["micro_f1"]["ci_high"] == .5
    assert l2["summary"]["macro_ap"]["mean_diff"] == 0
    assert {name: b["n"] for name, b in bins.items()} == dict(none=2, low=2, mid=2, high=2)
    for name in ("none", "low", "mid", "high"):
        b = bins[name]
        assert b["delta_micro_f1"] == b["delta_macro_f1"] == (.5 if name in ("none", "low") else 1)
        assert b["delta_macro_ap"] == (0 if name in ("none", "low") else .25)
        assert b["per_class_delta"]["a"]["delta_f1"] == b["delta_macro_f1"]
    assert result["per_class_delta"]["b"]["delta_f1"] == .75
    csv_path = tmp_path / "latex_ablation_paired.csv"
    json_path = tmp_path / "latex_ablation_details.json"
    save_latex_ablation_outputs(result, csv_path, json_path)
    assert read_json(json_path) == result
    assert pd.read_csv(csv_path)["delta_micro_f1"].tolist() == [.5, 1, 0, 1]


def test_ablation_empty_subsets_and_duplicate_seeds():
    y = np.eye(2)
    run = (42, y, .5, y, .5)
    args = (y, ["x", "y"], [0, 0], [0, 1], [1, 0])
    result = compute_latex_ablation([run], *args, n_boot=2)
    assert result["l2"]["both_untruncated_n"] == 0
    assert result["l3"]["high"]["n"] == 0
    assert result["l3"]["high"]["delta_macro_ap"] is None
    with pytest.raises(ValueError, match="Duplicate"):
        compute_latex_ablation([run, run], *args, n_boot=2)


def test_strict_sensitivity_excludes_only_cross_boundary():
    y = np.tile(np.eye(2), (2, 1))
    scores = y.copy()
    scores[[1, 2]] = 1 - scores[[1, 2]]
    result = evaluate_predictions(y, scores, .5, ["a", "b"], cross_boundary_mask=[0, 1, 1, 0])
    assert result["macro_f1"] == .5 and len(result["per_class"]) == 2
    assert result["strict_sensitivity"] == {
        "strict_n": 2, "strict_ratio": .5, "strict_macro_ap": 1,
        "strict_micro_f1": 1, "strict_macro_f1": 1,
    }
    empty = evaluate_predictions(y, scores, .5, ["a", "b"], cross_boundary_mask=[True] * 4)
    assert empty["strict_sensitivity"]["strict_n"] == 0
    assert empty["strict_sensitivity"]["strict_macro_ap"] is None


def test_reject_invalid_sample_masks():
    y = np.eye(2)
    run = (42, y, .5, y, .5)
    with pytest.raises(ValueError, match="binary flag"):
        compute_latex_ablation([run], y, ["x", "y"], [0, 1], [1, np.nan], [1, 1])
    with pytest.raises(ValueError, match="binary flag"):
        evaluate_predictions(y, y, .5, ["x", "y"], cross_boundary_mask=[False])


def test_frozen_audit_and_forced_isolation(tmp_path):
    root = tmp_path / "summary"
    artifact = tmp_path / "scores.npy"
    artifact.write_bytes(b"frozen")
    args = dict(run_ids=["run1"], git_commit="abc", git_tags=["freeze"],
                split_sha1="split", artifact_paths=[artifact])
    assert resolve_test_output_dir(root) == root
    path = write_test_audit(root, **args)
    assert path == root / "test_eval_audit.json"
    original = path.read_bytes()
    audit = read_json(path)
    assert audit["artifacts"] == {str(artifact): hashlib.sha256(b"frozen").hexdigest()}
    for key in ("run_ids", "git_commit", "git_tags", "split_sha1"):
        assert audit[key] == args[key]
    with pytest.raises(AuditLockError):
        resolve_test_output_dir(root)
    with pytest.raises(AuditLockError):
        write_test_audit(root, **args)
    forced = write_test_audit(root, force=True, **args)
    assert forced.is_file() and forced.parent.parent == root
    assert re.fullmatch(r"test_eval_forced_\d{8}-\d{6}", forced.parent.name)
    assert resolve_test_output_dir(root, force=True) != forced.parent
    assert path.read_bytes() == original


def test_audit_collision_during_hashing(tmp_path, monkeypatch):
    audit = tmp_path / "test_eval_audit.json"

    def concurrent_writer(path):
        audit.write_bytes(b"other writer")
        return "hash"

    monkeypatch.setattr("mal.evaluation.evaluate.sha256_of", concurrent_writer)
    with pytest.raises(AuditLockError):
        write_test_audit(
            tmp_path, run_ids=["run1"], git_commit="abc", git_tags=[],
            split_sha1="split", artifact_paths=[tmp_path / "scores.npy"],
        )
    assert audit.read_bytes() == b"other writer"


def test_latency_batch_one_warmup_excluded(monkeypatch):
    calls = []

    class Classifier:
        def predict_proba(self, texts):
            calls.append(texts)

    ticks = iter([0, .001, 1, 1.003, 2, 2.009])
    monkeypatch.setattr("mal.evaluation.latency.perf_counter", lambda: next(ticks))
    result = measure_latency(Classifier(), ["x", "y"], warmup=2, repeats=3, sync_cuda=False)
    assert calls == [["x"], ["y"], ["x"], ["y"], ["x"]]
    assert result == pytest.approx({"median_ms": 3, "p95_ms": 8.4, "mean_ms": 13 / 3, "n_repeats": 3})


def test_summary_cli_and_grouped_csv(tmp_path):
    models, out = tmp_path / "models", tmp_path / "summary"
    y = np.eye(2)
    metrics = evaluate_predictions(y, y, .5, ["a", "b"], [0, 1], [False, False])
    for seed, model in [(7, "cnn"), (9, "cnn"), (11, "lr")]:
        run = models / f"run{seed}"
        write_json(run / "meta.json", {
            "seed": seed, "exp_id": "exp1", "model_type": model, "text_variant": "keep",
            "val_metrics": {"macro_ap": .3}, "is_release_rep": seed == 7,
            "git_commit": "abcdef", "split_sha1": "split", "params_m": 2.5,
        })
        if model == "cnn":
            write_json(run / "metrics_val.json", {**metrics, "macro_ap": seed / 10})
            write_json(run / "metrics_test.json", {
                **metrics, "latency_cpu": {"median_ms": 2, "p95_ms": 3}, "truncation_rate": .1,
            })

    subprocess.run([
        sys.executable, "-B", "-m", "mal.evaluation.summarize",
        "--models-dir", str(models), "--summary-dir", str(out),
    ], check=True)
    runs = pd.read_csv(out / "experiments_summary.csv")
    assert list(runs.columns) == (
        "exp_id model_type text_variant seed run_id is_release_rep best_epoch train_time_min "
        "params_m weights_mb val_macro_ap val_micro_f1 val_macro_f1 test_macro_ap test_micro_ap "
        "test_macro_auc test_micro_f1 test_macro_f1 test_samples_f1 test_hamming test_subset_acc "
        "test_top1_primary test_top3_primary test_strict_macro_ap test_strict_macro_f1 "
        "latency_gpu_ms_median latency_gpu_ms_p95 latency_cpu_ms_median latency_cpu_ms_p95 "
        "truncation_rate git_commit split_sha1"
    ).split()
    runs = runs.set_index("run_id")
    assert runs.loc["run7", "test_hamming"] == 0
    assert runs.loc["run7", "test_strict_macro_f1"] == 1
    assert runs.loc["run7", "latency_cpu_ms_p95"] == 3
    assert runs.loc["run11", "val_macro_ap"] == .3 and pd.isna(runs.loc["run11", "test_macro_ap"])
    agg = pd.read_csv(out / "experiments_summary_agg.csv").set_index("model_type")
    assert len(agg) == 2 and agg.loc["cnn", "val_macro_ap_mean"] == .8
    assert agg.loc["cnn", "val_macro_ap_std"] == pytest.approx(np.std([.7, .9], ddof=1))
    classes = pd.read_csv(out / "per_class_metrics.csv")
    assert classes.groupby("split").size().to_dict() == {"test": 4, "val": 4}
    assert set(classes["label"]) == {"a", "b"}


def test_empty_summary_has_headers(tmp_path):
    paths = summarize(tmp_path / "models", tmp_path / "summary")
    assert len(paths) == 3 and all(pd.read_csv(path).empty for path in paths.values())


def test_linear_warmup_decay_reaches_zero():
    import torch
    from mal.training.train_nn import build_linear_warmup_decay_scheduler, compute_pos_weight

    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))], lr=3e-5)
    sched = build_linear_warmup_decay_scheduler(opt, total_steps=100, warmup_ratio=0.06)
    lrs = []
    for _ in range(100):
        opt.step()
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])
    assert max(lrs) == pytest.approx(3e-5)
    assert lrs[-1] == 0.0

    y = np.array([[1, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 1]], dtype=np.int32)
    assert compute_pos_weight(y, mode="unweighted") is None
    w = compute_pos_weight(y, mode="clip5", clip=5.0)
    assert w is not None and torch.all(w <= 5.0) and torch.all(w >= 1.0)
