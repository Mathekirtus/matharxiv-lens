"""Export run, seed-aggregate and per-class tables from saved evaluations."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from mal.config import project_root
from mal.utils import read_json

_GROUP = ["exp_id", "model_type", "text_variant"]
_VAL = ["macro_ap", "micro_f1", "macro_f1"]
_TEST = [
    "macro_ap", "micro_ap", "macro_auc", "micro_f1", "macro_f1", "samples_f1",
    "hamming", "subset_acc", "top1_primary", "top3_primary", "strict_macro_ap", "strict_macro_f1",
]
_NUMERIC = [
    "best_epoch", "train_time_min", "params_m", "weights_mb",
    *(f"val_{name}" for name in _VAL),
    *(f"test_{name}" for name in _TEST),
    "latency_gpu_ms_median", "latency_gpu_ms_p95", "latency_cpu_ms_median", "latency_cpu_ms_p95",
    "truncation_rate",
]
_ID = [*_GROUP, "seed", "run_id"]
_COLUMNS = [*_ID, "is_release_rep", *_NUMERIC, "git_commit", "split_sha1"]
_CLASS_COLUMNS = [
    *_ID, "split", "label", "ap", "precision", "recall", "f1", "support", "pred_count", "threshold",
]


def _load_split(run_dir, meta, split):
    metrics = dict(meta.get(f"{split}_metrics") or {})
    path = run_dir / f"metrics_{split}.json"
    if path.is_file():
        saved = read_json(path)
        metrics.update(saved)
        metrics.update(saved.get("metrics", {}))
    return metrics


def _summary_row(meta, val, test):
    row = {key: meta.get(key) for key in _COLUMNS}
    for key in _VAL:
        row[f"val_{key}"] = val.get(key)
    strict = test.get("strict_sensitivity") or {}
    for key in _TEST:
        source = "hamming_loss" if key == "hamming" else key
        row[f"test_{key}"] = strict.get(key, test.get(source, test.get(key)))
    for src in (val, test):
        if "truncation_rate" in src:
            row["truncation_rate"] = src["truncation_rate"]
    for src in (meta, val, test):
        for device in ("gpu", "cpu"):
            latency = src.get(f"latency_{device}") or src.get("latency", {}).get(device, {})
            for stat in ("median", "p95"):
                key = f"latency_{device}_ms_{stat}"
                row[key] = src.get(key, latency.get(f"{stat}_ms", row[key]))
    return row


def summarize(models_dir=None, summary_dir=None) -> dict[str, Path]:
    """Summarize available splits. Missing test results stay blank before freeze."""
    outputs = project_root() / "outputs"
    models = Path(models_dir) if models_dir is not None else outputs / "models"
    out = Path(summary_dir) if summary_dir is not None else outputs / "summary"
    rows, classes = [], []
    for path in sorted(models.glob("*/meta.json")):
        meta = read_json(path)
        if meta.get("is_smoke") or meta.get("is_ablation_pilot"):
            continue
        meta.setdefault("run_id", path.parent.name)
        val = _load_split(path.parent, meta, "val")
        test = _load_split(path.parent, meta, "test")
        row = _summary_row(meta, val, test)
        rows.append(row)
        identity = {key: row[key] for key in _ID}
        for split, metrics in (("val", val), ("test", test)):
            for record in metrics.get("per_class", []):
                classes.append({**record, **identity, "split": split})

    runs = pd.DataFrame(rows, columns=_COLUMNS)
    runs[_NUMERIC] = runs[_NUMERIC].apply(pd.to_numeric, errors="raise")
    aggregate = runs.groupby(_GROUP, dropna=False)[_NUMERIC].agg(["mean", "std"])
    aggregate.columns = [f"{key}_{stat}" for key, stat in aggregate.columns]
    tables = {
        "experiments_summary": runs,
        "experiments_summary_agg": aggregate.reset_index(),
        "per_class_metrics": pd.DataFrame(classes, columns=_CLASS_COLUMNS),
    }
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, table in tables.items():
        paths[name] = out / f"{name}.csv"
        table.to_csv(paths[name], index=False, encoding="utf-8")
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--summary-dir", type=Path, help="Destination directory for CSV files")
    args = parser.parse_args(argv)
    for path in summarize(args.models_dir, args.summary_dir).values():
        print(path)


if __name__ == "__main__":
    main()
