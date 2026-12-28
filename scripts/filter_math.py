"""CLI entry for streaming filter of raw Kaggle arXiv snapshot -> interim/math_all.parquet."""

from __future__ import annotations

import argparse
from pathlib import Path

from mal.config import load_paths, load_yaml, resolve_project_path
from mal.data.filter import stream_filter_math_snapshot


def main() -> int:
    parser = argparse.ArgumentParser(description="Filter arXiv metadata JSONL to math papers.")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--paths-config", default=None)
    parser.add_argument("--batch-size", type=int, default=50_000)
    args = parser.parse_args()

    data_cfg = load_yaml(args.data_config)
    paths = load_paths(args.paths_config)
    raw_json = Path(paths["raw_json"])
    interim_parquet = Path(paths["interim_parquet"])

    if not raw_json.exists():
        raise FileNotFoundError(f"Raw arXiv JSON not found: {raw_json}")

    processed_dir = resolve_project_path(data_cfg["outputs"]["processed_dir"])
    raw_meta_out = processed_dir / data_cfg["outputs"]["raw_meta_name"]
    filter_report_out = resolve_project_path("outputs/summary/filter_report.json")
    spotcheck_out = resolve_project_path("outputs/summary/primary_spotcheck_20.json")
    kaggle_view = raw_json.parent / "kaggle_dataset_view.json"

    print(f"Streaming {raw_json} -> {interim_parquet} ...")
    report = stream_filter_math_snapshot(
        raw_json,
        interim_parquet,
        aliases=data_cfg["aliases"],
        raw_meta_output=raw_meta_out,
        filter_report_output=filter_report_out,
        spotcheck_output=spotcheck_out,
        batch_size=args.batch_size,
        kaggle_view_json=kaggle_view if kaggle_view.exists() else None,
    )
    print(f"[filter_math] DONE: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
