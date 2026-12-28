"""Generate all 6 Train/Val EDA figures strictly without looking at Test (§3.8)."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from transformers import AutoTokenizer

from mal.config import resolve_project_path
from mal.data.build_dataset import load_label_config, load_split, make_multihot_matrix
from mal.data.clean import clean_text, combine_title_abstract
from mal.utils import read_json, write_json


def _configure_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 160
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]


def main() -> int:
    _configure_matplotlib()
    fig_dir = resolve_project_path("outputs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    label_cfg = load_label_config()
    labels = list(label_cfg["labels"])
    split_stats = read_json(resolve_project_path("data/processed/split_stats.json"))

    train_df = load_split("train")
    val_df = load_split("val")
    # NOTE (P0-02): EDA strictly uses Train (and Val for yearly volume/length check); NEVER touches Test!

    # 1. eda_class_distribution.png (Train pre-sample vs post-sample)
    pre_counts = [split_stats["pre_sample_train_primary_counts"][lbl] for lbl in labels]
    post_counts = [split_stats["per_split_primary_counts"]["train"][lbl] for lbl in labels]
    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(x - w / 2, pre_counts, width=w, label="Train 原始篇数 (2020-2022)", color="#4C78A8")
    ax.bar(x + w / 2, post_counts, width=w, label="分层抽样后 (上限 3,000)", color="#F58518")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("主类论文篇数")
    ax.set_title("Train (2020–2022) 各数学分支主类分布：抽样前 vs 抽样后")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_class_distribution.png")
    plt.close(fig)

    # 2. eda_label_cooccurrence.png (Train normalized co-occurrence heatmap)
    Y_tr = make_multihot_matrix(train_df, labels).astype(np.float64)
    cooc = Y_tr.T @ Y_tr
    diag = np.maximum(np.diag(cooc), 1.0)
    cooc_norm = cooc / diag[:, None]
    np.fill_diagonal(cooc_norm, 0.0)
    fig, ax = plt.subplots(figsize=(9.5, 8.0))
    sns.heatmap(
        cooc_norm,
        xticklabels=labels,
        yticklabels=labels,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        vmin=0.0,
        ax=ax,
        annot_kws={"size": 8},
    )
    ax.set_title("Train 标签条件共现概率 P(col | row)（对角线置零）")
    ax.set_xlabel("共现学科")
    ax.set_ylabel("给定学科")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_label_cooccurrence.png")
    plt.close(fig)

    # 3. eda_n_labels.png (Train n_labels distribution + cross-boundary revision ratio)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    n_counts = train_df["n_labels"].value_counts().sort_index()
    axes[0].bar(n_counts.index.astype(str), n_counts.values, color="#54A24B")
    for idx_i, (k, v) in enumerate(zip(n_counts.index, n_counts.values)):
        axes[0].text(idx_i, v, f"{v:,}\n({v/len(train_df)*100:.1f}%)", ha="center", va="bottom", fontsize=8)
    axes[0].set_title("Train 每篇论文目标标签数分布")
    axes[0].set_xlabel("目标标签数 n_labels")
    axes[0].set_ylabel("论文篇数")

    cb_splits = ["train", "val"]
    cb_vals = [split_stats["cross_boundary_ratio"][sp] * 100.0 for sp in cb_splits]
    axes[1].bar(["Train (修订>2022)", "Val (修订>2023)"], cb_vals, color=["#E45756", "#F58518"], width=0.5)
    for idx_i, val in enumerate(cb_vals):
        axes[1].text(idx_i, val + 0.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=10)
    axes[1].set_ylim(0, max(cb_vals + [15.0]) * 1.25)
    axes[1].set_ylabel("跨界修订比例 (%)")
    axes[1].set_title("跨时间边界修订比例（P0-01 风险审计）")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_n_labels.png")
    plt.close(fig)

    # 4. eda_yearly_volume.png (2020-2023 Train/Val pre-sample annual volume by branch)
    yearly_dict = split_stats["pre_sample_yearly_train_val"]
    years = sorted(int(y) for y in yearly_dict.keys())
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for lbl in labels:
        vals = [yearly_dict[str(y)][lbl] for y in years]
        ax.plot(years, vals, marker="o", linewidth=1.8, label=lbl)
    ax.axvline(2022.5, color="gray", linestyle="--", linewidth=1.2, label="Train / Val 边界")
    ax.set_xticks(years)
    ax.set_xlabel("首次提交年份")
    ax.set_ylabel("去重后主类论文篇数")
    ax.set_title("2020–2023（Train/Val）各数学分支年度论文量趋势")
    ax.legend(ncol=3, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_yearly_volume.png")
    plt.close(fig)

    # 5. eda_length_tokens.png (Train word count + SciBERT token length for keep vs strip)
    tok = AutoTokenizer.from_pretrained("allenai/scibert_scivocab_uncased", use_fast=True)
    tok.add_special_tokens({"additional_special_tokens": ["[MATH]"]})

    # Compute on all Train rows (batched fast tokenizer is ~2-3s for 36k rows)
    raw_texts = [
        combine_title_abstract(t, a)
        for t, a in zip(train_df["title"].tolist(), train_df["abstract"].tolist())
    ]
    keep_texts = [clean_text(x, "keep").text for x in raw_texts]
    strip_texts = [clean_text(x, "strip").text for x in raw_texts]

    keep_lens: list[int] = []
    strip_lens: list[int] = []
    bs = 1024
    for i in range(0, len(keep_texts), bs):
        enc_k = tok(keep_texts[i : i + bs], add_special_tokens=True, truncation=False, padding=False)
        enc_s = tok(strip_texts[i : i + bs], add_special_tokens=True, truncation=False, padding=False)
        keep_lens.extend(len(ids) for ids in enc_k["input_ids"])
        strip_lens.extend(len(ids) for ids in enc_s["input_ids"])

    keep_arr = np.asarray(keep_lens)
    strip_arr = np.asarray(strip_lens)
    word_arr = np.asarray([len(x.split()) for x in keep_texts])

    # Also compute Val length summary (still never touching Test!)
    val_raw = [
        combine_title_abstract(t, a)
        for t, a in zip(val_df["title"].tolist(), val_df["abstract"].tolist())
    ]
    val_keep = [clean_text(x, "keep").text for x in val_raw]
    val_strip = [clean_text(x, "strip").text for x in val_raw]
    val_keep_lens: list[int] = []
    val_strip_lens: list[int] = []
    for i in range(0, len(val_keep), bs):
        val_keep_lens.extend(
            len(ids) for ids in tok(val_keep[i : i + bs], add_special_tokens=True, truncation=False)["input_ids"]
        )
        val_strip_lens.extend(
            len(ids) for ids in tok(val_strip[i : i + bs], add_special_tokens=True, truncation=False)["input_ids"]
        )
    val_keep_arr = np.asarray(val_keep_lens)
    val_strip_arr = np.asarray(val_strip_lens)

    length_summary = {
        "train_word_p50": float(np.quantile(word_arr, 0.50)),
        "train_word_p95": float(np.quantile(word_arr, 0.95)),
        "train_scibert_keep_p50": float(np.quantile(keep_arr, 0.50)),
        "train_scibert_keep_p95": float(np.quantile(keep_arr, 0.95)),
        "train_scibert_keep_p99": float(np.quantile(keep_arr, 0.99)),
        "train_scibert_strip_p50": float(np.quantile(strip_arr, 0.50)),
        "train_scibert_strip_p95": float(np.quantile(strip_arr, 0.95)),
        "train_scibert_strip_p99": float(np.quantile(strip_arr, 0.99)),
        "train_trunc_rate_keep_384": float((keep_arr > 384).mean()),
        "train_trunc_rate_strip_384": float((strip_arr > 384).mean()),
        "val_trunc_rate_keep_384": float((val_keep_arr > 384).mean()),
        "val_trunc_rate_strip_384": float((val_strip_arr > 384).mean()),
        "train_keep_to_strip_len_ratio_mean": float((keep_arr / np.maximum(strip_arr, 1)).mean()),
    }
    write_json(resolve_project_path("outputs/summary/eda_length_stats.json"), length_summary)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    axes[0].hist(np.clip(word_arr, 0, 500), bins=45, color="#4C78A8", alpha=0.85)
    axes[0].axvline(np.quantile(word_arr, 0.95), color="#E45756", linestyle="--", label=f"P95={int(np.quantile(word_arr, 0.95))}")
    axes[0].set_title("Train 标题+摘要词数分布（截断显示至 500）")
    axes[0].set_xlabel("词数")
    axes[0].set_ylabel("篇数")
    axes[0].legend()

    axes[1].hist(np.clip(keep_arr, 0, 700), bins=50, alpha=0.6, color="#4C78A8", label=f"keep (P95={int(np.quantile(keep_arr,0.95))}, >384: {(keep_arr>384).mean()*100:.1f}%)")
    axes[1].hist(np.clip(strip_arr, 0, 700), bins=50, alpha=0.6, color="#F58518", label=f"strip (P95={int(np.quantile(strip_arr,0.95))}, >384: {(strip_arr>384).mean()*100:.1f}%)")
    axes[1].axvline(384, color="#E45756", linestyle="--", linewidth=1.6, label="max_len=384")
    axes[1].set_title("Train SciBERT Token 长度分布（keep vs strip）")
    axes[1].set_xlabel("Token 数（截断显示至 700）")
    axes[1].set_ylabel("篇数")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_length_tokens.png")
    plt.close(fig)

    # 6. eda_latex_density.png (Train per-class latex_count + 4 density bins)
    def _bin(c: int) -> str:
        if c == 0:
            return "无公式 (0)"
        if c <= 3:
            return "低 (1-3)"
        if c <= 8:
            return "中 (4-8)"
        return "高 (>=9)"

    bins_order = ["无公式 (0)", "低 (1-3)", "中 (4-8)", "高 (>=9)"]
    train_df = train_df.copy()
    train_df["latex_bin"] = train_df["latex_count"].map(_bin)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    bin_counts = train_df["latex_bin"].value_counts().reindex(bins_order, fill_value=0)
    axes[0].bar(bins_order, bin_counts.values, color=["#72B7B2", "#4C78A8", "#F58518", "#E45756"])
    for idx_i, v in enumerate(bin_counts.values):
        axes[0].text(idx_i, v, f"{v:,}\n({v/len(train_df)*100:.1f}%)", ha="center", va="bottom", fontsize=8)
    axes[0].set_title("Train 摘要公式密度四档划分")
    axes[0].set_ylabel("论文篇数")

    medians = train_df.groupby("primary")["latex_count"].median().reindex(labels)
    means = train_df.groupby("primary")["latex_count"].mean().reindex(labels)
    x = np.arange(len(labels))
    axes[1].bar(x, means.values, color="#4C78A8", alpha=0.85, label="平均公式片段数")
    axes[1].plot(x, medians.values, color="#E45756", marker="o", linewidth=1.8, label="中位数")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=30, ha="right")
    axes[1].set_ylabel("摘要数学环境片段数 latex_count")
    axes[1].set_title("Train 各数学分支摘要公式密度对比")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_latex_density.png")
    plt.close(fig)

    print(f"[eda] Saved 6 EDA figures to {fig_dir}")
    print(f"[eda] Length summary: {length_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
