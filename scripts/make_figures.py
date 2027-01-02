"""Generate all D8 classification/ablation/sensitivity figures and D9 retrieval/topic figures (§4.7.2)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from mal.config import resolve_project_path
from mal.data.build_dataset import load_label_config, load_split, make_multihot_matrix, make_primary_indices
from mal.evaluation.metrics import compute_metrics
from mal.evaluation.thresholds import apply_threshold_delta
from mal.utils import read_json


def _configure_matplotlib() -> None:
    sns.set_theme(
        style="whitegrid",
        rc={
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 160,
        },
    )


def _model_display_name(exp_id: str, model_type: str, variant: str) -> str:
    base = {"tfidf_lr": "TF-IDF+LR", "textcnn": "W2V+TextCNN", "scibert": "SciBERT"}.get(model_type, model_type)
    return f"{base}\n({variant})"


def _plot_main_table(agg_df: pd.DataFrame, split: str, out_path: Path) -> None:
    prefix = f"{split}_"
    cols = [
        ("Macro-AP", f"{prefix}macro_ap"),
        ("Micro-F1", f"{prefix}micro_f1"),
        ("Macro-F1", f"{prefix}macro_f1"),
        ("Top-1主类", f"{prefix}top1_primary") if f"{prefix}top1_primary_mean" in agg_df.columns else None,
        ("体积(MB)", "weights_mb"),
    ]
    cols = [c for c in cols if c is not None and f"{c[1]}_mean" in agg_df.columns]

    cell_text = []
    row_labels = []
    for _, row in agg_df.iterrows():
        row_labels.append(f"{row['exp_id']} · {row['model_type']} ({row['text_variant']})")
        vals = []
        for title, base_col in cols:
            m = row.get(f"{base_col}_mean")
            s = row.get(f"{base_col}_std")
            if pd.isna(m):
                vals.append("—")
            elif base_col == "weights_mb":
                vals.append(f"{float(m):.1f}")
            elif pd.isna(s) or float(s) == 0.0:
                vals.append(f"{float(m):.4f}")
            else:
                vals.append(f"{float(m):.4f} ± {float(s):.4f}")
        cell_text.append(vals)

    fig, ax = plt.subplots(figsize=(10.5, max(2.6, 0.55 * len(row_labels) + 1.4)))
    ax.axis("off")
    tbl = ax.table(
        cellText=cell_text,
        rowLabels=row_labels,
        colLabels=[c[0] for c in cols],
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1.0, 1.5)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2F5597")
            cell.set_text_props(color="white", weight="bold")
        elif r % 2 == 1:
            cell.set_facecolor("#F4F7FB")
    ax.set_title(f"主实验核心指标汇总（{split.upper()}，mean ± std）", pad=12, fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_compare_bar(agg_df: pd.DataFrame, split: str, out_path: Path) -> None:
    prefix = f"{split}_"
    metric_specs = [
        ("Macro-AP", f"{prefix}macro_ap"),
        ("Micro-F1", f"{prefix}micro_f1"),
        ("Macro-F1", f"{prefix}macro_f1"),
    ]
    if f"{prefix}top1_primary_mean" in agg_df.columns and agg_df[f"{prefix}top1_primary_mean"].notna().any():
        metric_specs.append(("Top-1主类(辅)", f"{prefix}top1_primary"))

    names = [_model_display_name(r["exp_id"], r["model_type"], r["text_variant"]) for _, r in agg_df.iterrows()]
    x = np.arange(len(names))
    w = 0.78 / len(metric_specs)
    palette = ["#4C78A8", "#F58518", "#54A24B", "#B279A2"]

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    for i, (label, col) in enumerate(metric_specs):
        means = agg_df[f"{col}_mean"].fillna(0.0).to_numpy()
        stds = agg_df[f"{col}_std"].fillna(0.0).to_numpy()
        offset = (i - (len(metric_specs) - 1) / 2) * w
        bars = ax.bar(x + offset, means, width=w, yerr=stds, capsize=3, label=label, color=palette[i % len(palette)])
        for bar, val in zip(bars, means):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0.55, 1.02)
    ax.set_ylabel("分数")
    ax.set_title(f"三类模型 × 双变体核心指标对比（{split.upper()}，含多种子误差棒）")
    ax.legend(ncol=len(metric_specs), loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_latex_ablation_layers(abl_details: dict[str, Any], labels: list[str], out_path: Path) -> None:
    keys = sorted(abl_details.keys())
    if not keys:
        return

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0))
    colors = {"exp1_tfidf_lr": "#4C78A8", "exp2_textcnn": "#F58518", "exp3_scibert": "#E45756"}
    pretty = {"exp1_tfidf_lr": "TF-IDF+LR", "exp2_textcnn": "W2V+TextCNN", "exp3_scibert": "SciBERT"}

    # Panel 1: L1 full vs L2 both-untruncated paired Δ Macro-AP with 95% bootstrap CI
    x = np.arange(len(keys))
    w = 0.34
    for layer_idx, (layer_key, layer_lbl, col_alpha) in enumerate(
        [("l1", "L1 全集", 0.92), ("l2", "L2 双侧未截断子集", 0.52)]
    ):
        means, err_lo, err_hi = [], [], []
        for k in keys:
            s = abl_details[k][layer_key]["summary"]["macro_ap"]
            m = float(s["mean_diff"])
            means.append(m)
            err_lo.append(max(0.0, m - float(s["ci_low"])))
            err_hi.append(max(0.0, float(s["ci_high"]) - m))
        offset = (layer_idx - 0.5) * w
        bars = axes[0].bar(
            x + offset,
            means,
            width=w,
            yerr=[err_lo, err_hi],
            capsize=4,
            alpha=col_alpha,
            label=layer_lbl,
            color="#4C78A8" if layer_idx == 0 else "#F58518",
        )
        for b, v in zip(bars, means):
            va = "bottom" if v >= 0 else "top"
            axes[0].text(b.get_x() + b.get_width() / 2, v, f"{v:+.4f}", ha="center", va=va, fontsize=7.5)
    axes[0].axhline(0.0, color="#333333", linewidth=1.0, linestyle="--")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([pretty.get(k, k) for k in keys])
    axes[0].set_ylabel("Δ Macro-AP (keep − strip)")
    axes[0].set_title("L1 全集 vs L2 双侧未截断（配对 95% CI）")
    axes[0].legend(fontsize=8)

    # Panel 2: L3 formula density bins (none / low / mid / high)
    bin_keys = ["none", "low", "mid", "high"]
    bin_labels = ["无(0)", "低(1-3)", "中(4-8)", "高(≥9)"]
    bx = np.arange(len(bin_keys))
    for k in keys:
        ys = [abl_details[k]["l3"][b]["delta_macro_ap"] for b in bin_keys]
        ys = [0.0 if v is None else float(v) for v in ys]
        axes[1].plot(bx, ys, marker="o", linewidth=2.0, label=pretty.get(k, k), color=colors.get(k))
    axes[1].axhline(0.0, color="#333333", linewidth=1.0, linestyle="--")
    axes[1].set_xticks(bx)
    axes[1].set_xticklabels(bin_labels)
    axes[1].set_xlabel("摘要公式片段数 latex_count 分组")
    axes[1].set_ylabel("Δ Macro-AP (keep − strip)")
    axes[1].set_title("L3 公式密度分组趋势")
    axes[1].legend(fontsize=8)

    # Panel 3: Per-class Δ AP for best/all models
    cx = np.arange(len(labels))
    cw = 0.8 / max(len(keys), 1)
    for i, k in enumerate(keys):
        vals = [float(abl_details[k]["per_class_delta"][lbl]["delta_ap"] or 0.0) for lbl in labels]
        axes[2].bar(
            cx + (i - (len(keys) - 1) / 2) * cw,
            vals,
            width=cw,
            label=pretty.get(k, k),
            color=colors.get(k),
            alpha=0.88,
        )
    axes[2].axhline(0.0, color="#333333", linewidth=1.0, linestyle="--")
    axes[2].set_xticks(cx)
    axes[2].set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    axes[2].set_ylabel("Δ AP (keep − strip)")
    axes[2].set_title("各数学分支 Δ AP 分解")
    axes[2].legend(fontsize=8)

    fig.suptitle("Exp-4 三层 LaTeX 公式消融分析（同种子配对差值 keep − strip）", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_per_class_f1(per_class_df: pd.DataFrame, split: str, labels: list[str], out_path: Path) -> None:
    sub = per_class_df[(per_class_df["split"] == split) & (per_class_df["text_variant"] == "keep")]
    if sub.empty:
        return
    piv = sub.groupby(["model_type", "label"])["f1"].mean().unstack("label").reindex(columns=labels)
    order = [m for m in ("tfidf_lr", "textcnn", "scibert") if m in piv.index]
    piv = piv.reindex(order)

    x = np.arange(len(labels))
    w = 0.78 / max(len(order), 1)
    palette = {"tfidf_lr": "#4C78A8", "textcnn": "#F58518", "scibert": "#E45756"}
    names = {"tfidf_lr": "TF-IDF+LR", "textcnn": "W2V+TextCNN", "scibert": "SciBERT"}

    fig, ax = plt.subplots(figsize=(12.0, 4.8))
    for i, m in enumerate(order):
        vals = piv.loc[m].to_numpy()
        ax.bar(x + (i - (len(order) - 1) / 2) * w, vals, width=w, label=names.get(m, m), color=palette.get(m))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylim(0.50, 1.0)
    ax.set_ylabel("F1 分数")
    ax.set_title(f"各数学分支 F1 三模型并排对比（{split.upper()} · keep 变体均值）")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_confusion_and_threshold_sweep(
    rep_run_dir: Path,
    split: str,
    labels: list[str],
    out_conf: Path,
    out_sweep: Path,
) -> None:
    df = load_split(split)
    y_true = make_multihot_matrix(df, labels)
    primary_idx = make_primary_indices(df, labels)
    meta = read_json(rep_run_dir / "meta.json")
    thresholds = meta["thresholds"]

    if split == "test" and (rep_run_dir / "predictions_test.parquet").exists():
        probs = pd.read_parquet(rep_run_dir / "predictions_test.parquet")[labels].to_numpy(dtype=np.float32)
    elif (rep_run_dir / "val_probs.npy").exists() and split == "val":
        probs = np.load(rep_run_dir / "val_probs.npy")
    else:
        return

    # 1) Row-normalized confusion matrix: top1_fallback vs true primary
    pred_top1 = np.argmax(probs, axis=1)
    C = len(labels)
    cm = np.zeros((C, C), dtype=np.float64)
    for t, p in zip(primary_idx, pred_top1):
        cm[t, p] += 1.0
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)

    fig, ax = plt.subplots(figsize=(9.5, 8.0))
    sns.heatmap(
        cm_norm,
        xticklabels=labels,
        yticklabels=labels,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        ax=ax,
        annot_kws={"size": 8},
    )
    ax.set_xlabel("模型最高分学科（top1_fallback）")
    ax.set_ylabel("真实主学科（primary）")
    ax.set_title(f"代表模型（{meta['model_type']} · {meta['text_variant']}）最高分学科混淆矩阵（{split.upper()}）")
    fig.tight_layout()
    fig.savefig(out_conf)
    plt.close(fig)

    # 2) Threshold delta sweep [-0.20, 0.20] on pure `predicted` (P0-03)
    deltas = np.linspace(-0.20, 0.20, 21)
    micro_f1s, macro_f1s, precs, recs, empties = [], [], [], [], []
    y_bool = y_true.astype(bool)
    for d in deltas:
        t_map = apply_threshold_delta(thresholds, float(d))
        t_vec = np.asarray([t_map[lbl] for lbl in labels], dtype=np.float32)
        pred = probs >= t_vec
        tp = float((y_bool & pred).sum())
        p_sum = float(pred.sum())
        y_sum = float(y_bool.sum())
        precs.append(tp / p_sum if p_sum > 0 else 0.0)
        recs.append(tp / y_sum if y_sum > 0 else 0.0)
        m = compute_metrics(y_true, probs, t_map, labels)
        micro_f1s.append(m["micro_f1"])
        macro_f1s.append(m["macro_f1"])
        empties.append(m["empty_pred_rate"])

    fig, ax1 = plt.subplots(figsize=(9.5, 4.8))
    ax1.plot(deltas, precs, marker="o", markersize=3.5, label="Micro Precision", color="#4C78A8")
    ax1.plot(deltas, recs, marker="s", markersize=3.5, label="Micro Recall", color="#54A24B")
    ax1.plot(deltas, micro_f1s, marker="^", markersize=4.0, linewidth=2.0, label="Micro-F1", color="#E45756")
    ax1.plot(deltas, macro_f1s, linestyle="--", linewidth=1.8, label="Macro-F1", color="#F58518")
    ax1.axvline(0.0, color="gray", linestyle=":", linewidth=1.2)
    ax1.set_xlabel("阈值统一平移 Δ")
    ax1.set_ylabel("Precision / Recall / F1")
    ax1.set_ylim(0.55, 1.0)

    ax2 = ax1.twinx()
    ax2.plot(deltas, np.asarray(empties) * 100.0, linestyle="-.", color="#79706E", label="空预测比例 (%)")
    ax2.set_ylabel("空预测比例 (%)")
    ax2.set_ylim(0.0, max(15.0, max(empties) * 125.0))

    lines1, lbls1 = ax1.get_legend_handles_labels()
    lines2, lbls2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lbls1 + lbls2, loc="lower left", fontsize=8.5)
    ax1.set_title(f"阈值平移 Δ 扫描曲线（纯 predicted 口径，允许空预测 · {split.upper()}）")
    fig.tight_layout()
    fig.savefig(out_sweep)
    plt.close(fig)


def _plot_speed_vs_score(runs_df: pd.DataFrame, split: str, out_path: Path) -> None:
    score_col = f"{split}_macro_ap"
    if score_col not in runs_df.columns:
        return
    # Pick best/representative run per model_type with latency measured
    points = []
    for mtype in ("tfidf_lr", "textcnn", "scibert"):
        sub = runs_df[runs_df["model_type"] == mtype]
        if sub.empty:
            continue
        rep = sub[sub["is_release_rep"] == True]
        row = rep.iloc[0] if not rep.empty else sub.sort_values(score_col, ascending=False).iloc[0]
        gpu_ms = row.get("latency_gpu_ms_median")
        cpu_ms = row.get("latency_cpu_ms_median")
        if pd.notna(gpu_ms):
            points.append((f"{mtype} (GPU)", float(gpu_ms), float(row[score_col]), float(row["weights_mb"])))
        if pd.notna(cpu_ms):
            points.append((f"{mtype} (CPU)", float(cpu_ms), float(row[score_col]), float(row["weights_mb"])))
    if not points:
        return

    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    palette = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2"]
    offsets = {
        "tfidf_lr (CPU)": (10, -24),
        "textcnn (GPU)": (8, 14),
        "textcnn (CPU)": (12, -4),
        "scibert (GPU)": (10, -16),
        "scibert (CPU)": (-118, -22),
    }
    for i, (name, ms, ap, mb) in enumerate(points):
        size = max(120.0, mb * 4.5)
        ax.scatter([ms], [ap], s=size, alpha=0.78, color=palette[i % len(palette)], edgecolors="black", linewidth=0.8)
        dx, dy = offsets.get(name, (8, 6))
        ax.annotate(
            f"{name}\n{ms:.1f} ms | {mb:.1f} MB | AP={ap:.4f}",
            (ms, ap),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75),
        )
    ax.set_xscale("log")
    ax.set_xlim(0.75, 110.0)
    ax.set_ylim(0.896, 0.931)
    ax.set_xlabel("单篇推理延迟中位数 (ms，对数刻度)")
    ax.set_ylabel(f"{split.upper()} Macro-AP")
    ax.set_title("速度–体积–精度权衡（气泡大小 = 磁盘权重体积 MB）")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_curves_nn(models_root: Path, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    found = False
    for idx, (mtype, title) in enumerate([("textcnn", "Exp-2 Word2Vec + TextCNN"), ("scibert", "Exp-3 SciBertMultiLabel")]):
        for hist_path in sorted(models_root.glob("*/history.csv")):
            meta = read_json(hist_path.parent / "meta.json")
            if meta.get("is_smoke") or meta.get("is_ablation_pilot") or meta.get("model_type") != mtype:
                continue
            hdf = pd.read_csv(hist_path)
            if hdf.empty:
                continue
            found = True
            lbl = f"{meta['text_variant']} s{meta['seed']}"
            style = "-" if meta["text_variant"] == "keep" else "--"
            axes[idx].plot(hdf["epoch"], hdf["val_macro_ap"], marker="o", linestyle=style, label=lbl, alpha=0.85)
        axes[idx].set_xlabel("Epoch")
        axes[idx].set_ylabel("Val Macro-AP")
        axes[idx].set_title(f"{title} 验证集 Macro-AP 收敛曲线")
        axes[idx].legend(fontsize=7.5, ncol=2)
    if found:
        fig.tight_layout()
        fig.savefig(out_path)
    plt.close(fig)


def _plot_revision_sensitivity(runs_df: pd.DataFrame, out_path: Path) -> None:
    if "test_strict_macro_ap" not in runs_df.columns or runs_df["test_strict_macro_ap"].isna().all():
        return
    agg = (
        runs_df.groupby(["exp_id", "model_type", "text_variant"])[
            ["test_macro_ap", "test_strict_macro_ap", "test_macro_f1", "test_strict_macro_f1"]
        ]
        .mean()
        .reset_index()
    )
    names = [_model_display_name(r["exp_id"], r["model_type"], r["text_variant"]) for _, r in agg.iterrows()]
    x = np.arange(len(names))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for i, (m_full, m_strict, title) in enumerate(
        [
            ("test_macro_ap", "test_strict_macro_ap", "Macro-AP：全 Test vs 无跨界修订子集"),
            ("test_macro_f1", "test_strict_macro_f1", "Macro-F1：全 Test vs 无跨界修订子集"),
        ]
    ):
        axes[i].bar(x - w / 2, agg[m_full], width=w, label="全测试集 (n=6,000)", color="#4C78A8")
        axes[i].bar(x + w / 2, agg[m_strict], width=w, label="严格无跨界修订子集", color="#54A24B")
        for xi, (v1, v2) in enumerate(zip(agg[m_full], agg[m_strict])):
            axes[i].text(xi, max(v1, v2) + 0.006, f"Δ={v2 - v1:+.4f}", ha="center", va="bottom", fontsize=7.5)
        axes[i].set_xticks(x)
        axes[i].set_xticklabels(names, fontsize=8.5)
        axes[i].set_ylim(0.65, 1.0)
        axes[i].set_title(title)
        axes[i].legend(fontsize=8.5)
    fig.suptitle("P0-01 跨时间边界修订敏感性评估（排除 2025+ 修订论文）", fontsize=12.5, weight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_retrieval_p5(ret_eval_path: Path, out_path: Path) -> None:
    if not ret_eval_path.exists():
        return
    data = read_json(ret_eval_path)
    rows = data.get("baselines", [])
    if not rows:
        return
    names = [r["name"] for r in rows]
    lbl_p5 = [float(r["label_p_at_k"]) for r in rows]
    pri_p5 = [float(r["primary_p_at_k"]) for r in rows]

    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    b1 = ax.bar(x - w / 2, lbl_p5, width=w, label="标签一致 P@5（至少共享 1 个目标标签）", color="#4C78A8")
    b2 = ax.bar(x + w / 2, pri_p5, width=w, label="主类一致 P@5", color="#F58518")
    for b, v in zip(b1, lbl_p5):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    for b, v in zip(b2, pri_p5):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Precision@5")
    ax.set_title("相似论文检索 6 基线离线对比（Test 查询 → Train+Val 检索库）")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_topic_map(sample_csv: Path, out_path: Path) -> None:
    if not sample_csv.exists():
        return
    df = pd.read_csv(sample_csv)
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    sns.scatterplot(
        data=df,
        x="pc1",
        y="pc2",
        hue="primary",
        palette="tab20",
        s=14,
        alpha=0.62,
        linewidth=0,
        ax=ax,
    )
    ax.set_xlabel("主成分 PC1（Train 拟合 PCA）")
    ax.set_ylabel("主成分 PC2（Train 拟合 PCA）")
    ax.set_title("Train+Val 数学论文 SciBERT 语义嵌入 PCA 二维主题图谱")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title="主学科", markerscale=1.6, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate MathArXiv-Lens report & dashboard figures.")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--summary-dir", default="outputs/summary")
    parser.add_argument("--models-root", default="outputs/models")
    parser.add_argument("--fig-dir", default="outputs/figures")
    args = parser.parse_args()

    _configure_matplotlib()
    summary_dir = resolve_project_path(args.summary_dir)
    models_root = resolve_project_path(args.models_root)
    fig_dir = resolve_project_path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    labels = list(load_label_config()["labels"])

    runs_csv = summary_dir / "experiments_summary.csv"
    agg_csv = summary_dir / "experiments_summary_agg.csv"
    per_cls_csv = summary_dir / "per_class_metrics.csv"

    if agg_csv.exists() and runs_csv.exists():
        runs_df = pd.read_csv(runs_csv)
        agg_df = pd.read_csv(agg_csv)
        if not agg_df.empty:
            _plot_main_table(agg_df, args.split, fig_dir / "fig_main_table.png")
            _plot_compare_bar(agg_df, args.split, fig_dir / "fig_compare_bar.png")
            _plot_speed_vs_score(runs_df, args.split, fig_dir / "fig_speed_vs_score.png")
            if args.split == "test":
                _plot_revision_sensitivity(runs_df, fig_dir / "fig_revision_sensitivity.png")

            # Representative model for confusion matrix & threshold sweep (prefer scibert rep)
            scibert_reps = runs_df[(runs_df["model_type"] == "scibert") & (runs_df["is_release_rep"] == True)]
            if not scibert_reps.empty:
                rep_id = str(scibert_reps.iloc[0]["run_id"])
            else:
                rep_id = str(runs_df.sort_values(f"{args.split}_macro_ap", ascending=False).iloc[0]["run_id"])
            _plot_confusion_and_threshold_sweep(
                models_root / rep_id,
                args.split,
                labels,
                fig_dir / "fig_confusion_pairs.png",
                fig_dir / "fig_threshold_sweep.png",
            )

    if per_cls_csv.exists():
        _plot_per_class_f1(pd.read_csv(per_cls_csv), args.split, labels, fig_dir / "fig_per_class_f1.png")

    abl_json = summary_dir / "latex_ablation_details.json"
    if abl_json.exists():
        _plot_latex_ablation_layers(read_json(abl_json), labels, fig_dir / "fig_latex_ablation_layers.png")

    _plot_curves_nn(models_root, fig_dir / "fig_curves_nn.png")
    _plot_retrieval_p5(summary_dir / "retrieval_baselines_eval.json", fig_dir / "fig_retrieval_p5.png")
    _plot_topic_map(summary_dir / "topic_map_sample.csv", fig_dir / "fig_topic_map.png")

    print(f"[make_figures] Generated figures in {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
