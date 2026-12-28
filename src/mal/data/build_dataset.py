"""Build leakage-free dataset papers_v1.parquet with Train-only frozen labels (D2 / data-v1)."""

from __future__ import annotations

import argparse
import re
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mal.config import load_paths, load_yaml, resolve_project_path
from mal.data.clean import clean_text
from mal.data.labels import freeze_target_labels_from_train, parse_categories
from mal.utils import now_iso, read_json, sha1_of, text_sha1, write_json

_WITHDRAWN_RE = re.compile(
    r"(?i)(?:^\s*withdrawn\b|\bthis\s+(?:paper|article|preprint|manuscript)\s+"
    r"(?:has\s+been|is|was)\s+withdrawn\b|\bwithdrawn\s+by\s+the\s+author|\bpaper\s+withdrawn\b)"
)


def is_withdrawn_abstract(abstract: str) -> bool:
    """Detect withdrawn paper notices in abstract text."""
    return bool(_WITHDRAWN_RE.search(abstract or ""))


def _assign_split(year: int, train_years: set[int], val_years: set[int], test_years: set[int]) -> str | None:
    if year in train_years:
        return "train"
    if year in val_years:
        return "val"
    if year in test_years:
        return "test"
    return None


def _is_cross_boundary(split: str, last_dt: date, train_cut: date, val_cut: date, test_cut: date) -> bool:
    if split == "train":
        return last_dt > train_cut
    if split == "val":
        return last_dt > val_cut
    if split == "test":
        return last_dt > test_cut
    return False


def build_dataset(
    data_cfg: dict[str, Any],
    interim_parquet: str | Path,
) -> pd.DataFrame:
    """Construct papers_v1.parquet, label_config.json, SPLITS_SHA1.txt, and split_stats.json."""
    df = pd.read_parquet(interim_parquet)
    raw_count = len(df)

    # Normalize dates
    df["first_date"] = pd.to_datetime(df["first_date"]).dt.date
    df["last_version_date"] = pd.to_datetime(df["last_version_date"]).dt.date
    df["year"] = df["first_date"].map(lambda d: int(d.year))

    # Year window (2020-2024 only; >=2025 excluded from all splits)
    train_years = set(int(y) for y in data_cfg["splits"]["train_years"])
    val_years = set(int(y) for y in data_cfg["splits"]["val_years"])
    test_years = set(int(y) for y in data_cfg["splits"]["test_years"])
    df["split"] = df["year"].map(lambda y: _assign_split(y, train_years, val_years, test_years))
    df = df[df["split"].notna()].copy()
    after_year_count = len(df)

    # Normalize whitespace on title & abstract
    df["title"] = df["title"].astype(str).map(lambda s: " ".join(s.split()))
    df["abstract"] = df["abstract"].astype(str).map(lambda s: " ".join(s.split()))

    # Quality filtering
    min_words = int(data_cfg["quality_filter"]["min_abstract_words"])
    exclude_withdrawn = bool(data_cfg["quality_filter"].get("exclude_withdrawn", True))
    word_counts = df["abstract"].map(lambda s: len(s.split()))
    valid_mask = (df["title"].str.len() > 0) & (word_counts >= min_words)
    if exclude_withdrawn:
        valid_mask &= ~df["abstract"].map(is_withdrawn_abstract)
    df = df[valid_mask].copy()
    after_quality_count = len(df)

    # Deduplication by arxiv_id and lowercase text_sha1 (keep earliest first_date)
    df["text_sha1"] = [
        text_sha1(f"{t} {a}", preserve_case=False)
        for t, a in zip(df["title"].tolist(), df["abstract"].tolist())
    ]
    df = df.sort_values(["first_date", "arxiv_id"], kind="mergesort").reset_index(drop=True)

    dup_id_mask = df.duplicated(subset=["arxiv_id"], keep="first")
    dup_text_mask = (~dup_id_mask) & df.duplicated(subset=["text_sha1"], keep="first")
    dup_rows = df[dup_id_mask | dup_text_mask][
        ["arxiv_id", "first_date", "split", "categories_raw", "text_sha1"]
    ].copy()
    dup_rows["dup_reason"] = np.where(dup_id_mask[dup_id_mask | dup_text_mask], "arxiv_id", "text_sha1")

    dup_csv = resolve_project_path(data_cfg["outputs"]["duplicates_csv"])
    dup_csv.parent.mkdir(parents=True, exist_ok=True)
    dup_rows.to_csv(dup_csv, index=False)

    df = df[~(dup_id_mask | dup_text_mask)].copy().reset_index(drop=True)
    after_dedup_count = len(df)

    # Alias normalization & primary parsing (before freezing labels)
    aliases = dict(data_cfg["aliases"])
    excluded = set(data_cfg["excluded"])
    parsed_primary: list[str | None] = []
    for cats in df["categories_raw"].tolist():
        p, _, _ = parse_categories(cats, aliases=aliases, excluded=excluded, target_set=None)
        parsed_primary.append(p)
    df["primary"] = parsed_primary
    df = df[df["primary"].notna() & (~df["primary"].isin(excluded))].copy()

    # P0-02: Freeze target labels STRICTLY using Train (2020-2022) only!
    train_primaries = df.loc[df["split"] == "train", "primary"].tolist()
    label_config = freeze_target_labels_from_train(train_primaries, data_cfg)
    target_labels = list(label_config["labels"])
    target_set = set(target_labels)

    # Keep only rows whose primary is in frozen target_set, and compute full multi-hot labels
    df = df[df["primary"].isin(target_set)].copy().reset_index(drop=True)
    labels_col: list[list[str]] = []
    others_col: list[list[str]] = []
    for cats in df["categories_raw"].tolist():
        _, lbls, others = parse_categories(
            cats, aliases=aliases, excluded=excluded, target_set=target_set
        )
        labels_col.append(lbls)
        others_col.append(others)
    df["labels"] = labels_col
    df["other_categories"] = others_col
    df["n_labels"] = [len(x) for x in labels_col]

    # Record pre-sampling Train primary distribution for EDA
    pre_sample_train_counts = (
        df[df["split"] == "train"]["primary"].value_counts().reindex(target_labels, fill_value=0).to_dict()
    )
    pre_sample_yearly_counts = (
        df[df["split"].isin(["train", "val"])]
        .groupby(["year", "primary"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=target_labels, fill_value=0)
    )

    # Mark cross-boundary revisions (P0-01)
    train_cut = date.fromisoformat(data_cfg["cross_boundary"]["train_cutoff"])
    val_cut = date.fromisoformat(data_cfg["cross_boundary"]["val_cutoff"])
    test_cut = date(max(test_years), 12, 31)
    df["cross_boundary_revision"] = [
        _is_cross_boundary(sp, ldt, train_cut, val_cut, test_cut)
        for sp, ldt in zip(df["split"].tolist(), df["last_version_date"].tolist())
    ]

    # Stratified sampling by (split, primary) with fixed seed
    rng = np.random.default_rng(int(data_cfg["sampling"]["seed"]))
    max_caps = data_cfg["sampling"]["max_per_primary"]
    sampled_parts: list[pd.DataFrame] = []
    for sp in ("train", "val", "test"):
        cap = int(max_caps[sp])
        sp_df = df[df["split"] == sp]
        for lbl in target_labels:
            grp = sp_df[sp_df["primary"] == lbl].sort_values("arxiv_id", kind="mergesort")
            if len(grp) > cap:
                chosen = np.sort(rng.choice(len(grp), size=cap, replace=False))
                grp = grp.iloc[chosen]
            sampled_parts.append(grp)

    df = pd.concat(sampled_parts, ignore_index=True)

    # Extract cleaning metadata (has_latex, latex_count, msc_stripped, unmatched_dollar) on abstract
    has_latex_list: list[bool] = []
    latex_count_list: list[int] = []
    msc_stripped_list: list[bool] = []
    unmatched_count = 0
    for abs_text in df["abstract"].tolist():
        res = clean_text(abs_text, variant="keep")
        has_latex_list.append(res.has_latex)
        latex_count_list.append(res.latex_count)
        msc_stripped_list.append(res.msc_stripped)
        if res.unmatched_dollar:
            unmatched_count += 1

    df["has_latex"] = has_latex_list
    df["latex_count"] = np.asarray(latex_count_list, dtype=np.int32)
    df["msc_stripped"] = msc_stripped_list
    df["version_count"] = df["version_count"].astype(np.int32)
    df["n_labels"] = df["n_labels"].astype(np.int32)
    df["year"] = df["year"].astype(np.int32)

    # Enforce canonical column order matching docs/interfaces.md
    cols = [
        "arxiv_id",
        "title",
        "abstract",
        "text_sha1",
        "categories_raw",
        "primary",
        "labels",
        "other_categories",
        "n_labels",
        "first_date",
        "last_version_date",
        "version_count",
        "cross_boundary_revision",
        "year",
        "split",
        "authors_parsed",
        "has_latex",
        "latex_count",
        "msc_stripped",
    ]
    df = df[cols].sort_values(["split", "first_date", "arxiv_id"], kind="mergesort").reset_index(drop=True)

    # Write processed frozen artifacts
    processed_dir = resolve_project_path(data_cfg["outputs"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = processed_dir / data_cfg["outputs"]["parquet_name"]
    label_cfg_path = processed_dir / data_cfg["outputs"]["label_config_name"]
    sha1_path = processed_dir / data_cfg["outputs"]["sha1_name"]
    stats_path = processed_dir / data_cfg["outputs"]["stats_name"]

    df.to_parquet(parquet_path, index=False, engine="pyarrow")
    parquet_sha1 = sha1_of(parquet_path)
    sha1_path.write_text(f"{parquet_sha1}\n", encoding="utf-8")
    write_json(label_cfg_path, label_config)

    # Build split_stats.json
    split_counts = {sp: int((df["split"] == sp).sum()) for sp in ("train", "val", "test")}
    cb_ratios = {
        sp: float(df.loc[df["split"] == sp, "cross_boundary_revision"].mean())
        for sp in ("train", "val", "test")
    }
    cb_counts = {
        sp: int(df.loc[df["split"] == sp, "cross_boundary_revision"].sum())
        for sp in ("train", "val", "test")
    }
    per_split_primary = {
        sp: df.loc[df["split"] == sp, "primary"].value_counts().reindex(target_labels, fill_value=0).to_dict()
        for sp in ("train", "val", "test")
    }
    per_split_positive = {}
    for sp in ("train", "val", "test"):
        sp_labels = df.loc[df["split"] == sp, "labels"].tolist()
        pos_map = {lbl: 0 for lbl in target_labels}
        for ls in sp_labels:
            for lbl in ls:
                pos_map[lbl] += 1
        per_split_positive[sp] = pos_map

    split_stats = {
        "created_at": now_iso(),
        "parquet_sha1": parquet_sha1,
        "parquet_mb": round(parquet_path.stat().st_size / (1024**2), 3),
        "raw_math_rows": int(raw_count),
        "after_year_window": int(after_year_count),
        "after_quality_filter": int(after_quality_count),
        "after_dedup": int(after_dedup_count),
        "duplicates_removed": int(len(dup_rows)),
        "sample_seed": int(data_cfg["sampling"]["seed"]),
        "split_counts": split_counts,
        "total_rows": int(len(df)),
        "multi_label_ratio": {
            sp: float((df.loc[df["split"] == sp, "n_labels"] > 1).mean())
            for sp in ("train", "val", "test")
        },
        "cross_boundary_count": cb_counts,
        "cross_boundary_ratio": cb_ratios,
        "msc_stripped_ratio": {
            sp: float(df.loc[df["split"] == sp, "msc_stripped"].mean())
            for sp in ("train", "val", "test")
        },
        "has_latex_ratio": {
            sp: float(df.loc[df["split"] == sp, "has_latex"].mean())
            for sp in ("train", "val", "test")
        },
        "pre_sample_train_primary_counts": {k: int(v) for k, v in pre_sample_train_counts.items()},
        "pre_sample_yearly_train_val": {
            str(int(yr)): {lbl: int(pre_sample_yearly_counts.loc[yr, lbl]) for lbl in target_labels}
            for yr in pre_sample_yearly_counts.index
        },
        "per_split_primary_counts": per_split_primary,
        "per_split_positive_counts": per_split_positive,
        "year_ranges": {
            sp: [int(df.loc[df["split"] == sp, "year"].min()), int(df.loc[df["split"] == sp, "year"].max())]
            for sp in ("train", "val", "test")
        },
    }
    write_json(stats_path, split_stats)

    latex_report = {
        "total_papers": int(len(df)),
        "has_latex_count": int(df["has_latex"].sum()),
        "has_latex_ratio": float(df["has_latex"].mean()),
        "msc_stripped_count": int(df["msc_stripped"].sum()),
        "msc_stripped_ratio": float(df["msc_stripped"].mean()),
        "unmatched_dollar_count": int(unmatched_count),
        "unmatched_dollar_ratio": float(unmatched_count / max(len(df), 1)),
        "latex_count_quantiles": {
            q: float(np.quantile(df["latex_count"].to_numpy(), float(q)))
            for q in ("0.25", "0.50", "0.75", "0.90", "0.95", "0.99")
        },
    }
    write_json(resolve_project_path(data_cfg["outputs"]["latex_parse_report"]), latex_report)
    return df


def load_label_config(processed_dir: str | Path = "data/processed") -> dict[str, Any]:
    """Load frozen label_config.json."""
    return read_json(resolve_project_path(processed_dir) / "label_config.json")


def load_dataset(processed_dir: str | Path = "data/processed") -> pd.DataFrame:
    """Load full papers_v1.parquet."""
    path = resolve_project_path(processed_dir) / "papers_v1.parquet"
    df = pd.read_parquet(path)
    return df


def load_split(name: str, processed_dir: str | Path = "data/processed") -> pd.DataFrame:
    """Load one split ('train', 'val', or 'test') from papers_v1.parquet."""
    if name not in ("train", "val", "test"):
        raise ValueError(f"Unknown split: {name!r}")
    df = load_dataset(processed_dir)
    return df[df["split"] == name].reset_index(drop=True)


def make_multihot_matrix(df: pd.DataFrame, labels: list[str]) -> np.ndarray:
    """Convert `labels` list column to binary float32 matrix [N, C]."""
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
    y = np.zeros((len(df), len(labels)), dtype=np.int32)
    for i, ls in enumerate(df["labels"].tolist()):
        for lbl in ls:
            if lbl in label_to_idx:
                y[i, label_to_idx[lbl]] = 1
    return y


def make_primary_indices(df: pd.DataFrame, labels: list[str]) -> np.ndarray:
    """Convert `primary` column to class index array [N]."""
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
    return np.asarray([label_to_idx[p] for p in df["primary"].tolist()], dtype=np.int64)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build frozen papers_v1.parquet dataset.")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--paths-config", default=None)
    args = parser.parse_args()

    data_cfg = load_yaml(args.config)
    paths = load_paths(args.paths_config)
    interim = Path(paths["interim_parquet"])
    if not interim.exists():
        raise FileNotFoundError(f"Interim parquet not found: {interim}")

    df = build_dataset(data_cfg, interim)
    print(f"[build_dataset] Built papers_v1.parquet with {len(df):,} rows.")
    for sp in ("train", "val", "test"):
        sub = df[df["split"] == sp]
        print(
            f"  {sp:5s}: n={len(sub):6,}, multi_label={float((sub['n_labels']>1).mean()):.3f}, "
            f"cross_boundary={float(sub['cross_boundary_revision'].mean()):.3f}, "
            f"has_latex={float(sub['has_latex'].mean()):.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
