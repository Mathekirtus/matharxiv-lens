"""MathArXiv-Lens Streamlit Web Application (MVP -> Full 3-Tab Interactive System)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pandas as pd
import streamlit as st

from mal.app.components import (
    render_attribution_section,
    render_latency_footer,
    render_prediction_summary,
    render_score_chart,
    render_similar_papers,
)
from mal.app.texts import APP_SUBTITLE, APP_TITLE, COMPLIANCE_NOTICE, DEFAULT_ZH_NAMES, TAB_NAMES, format_label
from mal.config import resolve_project_path
from mal.inference.api import InferenceCache, analyze
from mal.inference.arxiv_api import ArxivFetchError
from mal.inference.validate import InvalidInputError
from mal.models.loader import load_classifier
from mal.utils import read_json


def _discover_models() -> list[dict[str, Any]]:
    """Discover available trained model runs (preferring release_manifest representatives first)."""
    manifest_path = resolve_project_path("outputs/summary/release_manifest.json")
    models_root = resolve_project_path("outputs/models")
    discovered: list[dict[str, Any]] = []
    seen: set[str] = set()

    if manifest_path.exists():
        manifest = read_json(manifest_path)
        for rep in manifest.get("representatives", []):
            run_id = rep["run_id"]
            run_dir = models_root / run_id
            if (run_dir / "meta.json").exists():
                meta = read_json(run_dir / "meta.json")
                discovered.append({"run_id": run_id, "run_dir": run_dir, "meta": meta, "is_rep": True})
                seen.add(run_id)

    if models_root.exists():
        for meta_file in sorted(models_root.glob("*/meta.json"), reverse=True):
            meta = read_json(meta_file)
            run_id = str(meta.get("run_id", meta_file.parent.name))
            if run_id in seen or meta.get("is_smoke"):
                continue
            discovered.append({"run_id": run_id, "run_dir": meta_file.parent, "meta": meta, "is_rep": False})
            seen.add(run_id)

    # Order: scibert keep/strip -> textcnn -> tfidf
    order = {"scibert": 0, "textcnn": 1, "tfidf_lr": 2}
    discovered.sort(
        key=lambda x: (
            0 if x["is_rep"] else 1,
            order.get(str(x["meta"].get("model_type")), 9),
            0 if x["meta"].get("text_variant") == "keep" else 1,
            -float(x["meta"].get("val_metrics", {}).get("macro_ap", 0.0)),
        )
    )
    return discovered


def _load_zh_names() -> dict[str, str]:
    path = resolve_project_path("data/processed/label_config.json")
    if path.exists():
        return dict(read_json(path).get("zh_names", DEFAULT_ZH_NAMES))
    return dict(DEFAULT_ZH_NAMES)


def _load_demo_samples() -> list[dict[str, Any]]:
    path = resolve_project_path("demo_samples/samples.json")
    if path.exists():
        return list(read_json(path))
    return [
        {
            "id": "demo-01",
            "category_tag": "跨学科示例 (AP + PR)",
            "title": "Global regularity and invariant measures for stochastic Navier-Stokes equations",
            "abstract": (
                "We study the global well-posedness and ergodicity of stochastic Navier-Stokes equations "
                "driven by degenerate noise on the two-dimensional torus $\\mathbb{T}^2$. Using Sobolev energy "
                "estimates for the vorticity $\\omega = \\nabla \\times u$ and Malliavin calculus, we establish "
                "exponential mixing of the Markov semigroup in weighted Wasserstein metrics."
            ),
            "arxiv_id": None,
            "labels": ["math.AP", "math.PR"],
        },
        {
            "id": "demo-02",
            "category_tag": "代数几何示例 (AG)",
            "title": "Derived equivalences of coherent sheaves on smooth projective varieties",
            "abstract": (
                "Let $X$ be a smooth projective variety over an algebraically closed field of characteristic zero. "
                "We construct Bridgeland stability conditions on the bounded derived category $D^b(\\mathrm{Coh}(X))$ "
                "of coherent $\\mathcal{O}_X$-modules and analyze wall-crossing phenomena for moduli spaces of stable bundles."
            ),
            "arxiv_id": None,
            "labels": ["math.AG"],
        },
    ]


@st.cache_resource(show_spinner="正在加载本地分类模型...")
def _cached_classifier(run_dir_str: str, device: str = "auto"):
    return load_classifier(run_dir_str, device=device)


@st.cache_resource(show_spinner="正在加载本地检索索引...")
def _cached_index(index_path_str: str, model_run_dir_str: str | None):
    from mal.retrieval.index import load_retrieval_index

    clf = _cached_classifier(model_run_dir_str) if model_run_dir_str else None
    return load_retrieval_index(index_path_str, clf=clf)


def _find_index_options(models: list[dict[str, Any]]) -> dict[str, tuple[Path, str | None]]:
    idx_dir = resolve_project_path("outputs/index")
    opts: dict[str, tuple[Path, str | None]] = {}
    scibert_idx = idx_dir / "index_scibert_pca256.npz"
    tfidf_idx = idx_dir / "index_tfidf_sparse.npz"

    scibert_run = next((str(m["run_dir"]) for m in models if m["meta"].get("model_type") == "scibert"), None)
    tfidf_run = next((str(m["run_dir"]) for m in models if m["meta"].get("model_type") == "tfidf_lr"), None)

    if scibert_idx.exists() and scibert_run:
        opts["SciBERT 语义检索 (PCA-256)"] = (scibert_idx, scibert_run)
    if tfidf_idx.exists() and tfidf_run:
        opts["TF-IDF 稀疏关键词检索 (零降维)"] = (tfidf_idx, tfidf_run)
    return opts


def _render_tab_dashboard() -> None:
    st.subheader("四组对比实验与三层 LaTeX 消融总览")
    agg_path = resolve_project_path("outputs/summary/experiments_summary_agg.csv")
    ablation_path = resolve_project_path("outputs/summary/latex_ablation_paired.csv")
    fig_dir = resolve_project_path("outputs/figures")

    if agg_path.exists():
        st.markdown("#### 主实验汇总（Val / Test 核心指标）")
        st.dataframe(pd.read_csv(agg_path), width="stretch", hide_index=True)
    else:
        st.info("尚未生成完整多模型汇总表（`outputs/summary/experiments_summary_agg.csv`）。待 D8 冻结评估后自动展示。")

    if ablation_path.exists():
        st.markdown("#### Exp-4 三层 LaTeX 公式消融配对差值（keep − strip）")
        st.dataframe(pd.read_csv(ablation_path), width="stretch", hide_index=True)

    fig_specs = [
        ("主指标对比", "fig_compare_bar.png"),
        ("三层 LaTeX 公式消融（全集 / 双侧未截断 / 密度分组）", "fig_latex_ablation_layers.png"),
        ("跨时间边界修订敏感性对照（P0-01）", "fig_revision_sensitivity.png"),
        ("相似检索 6 基线 P@5 对比", "fig_retrieval_p5.png"),
        ("推理延迟 vs Macro-AP 权衡", "fig_speed_vs_score.png"),
        ("各学科 F1 并排对比", "fig_per_class_f1.png"),
        ("最高分学科 vs 真实主类混淆矩阵", "fig_confusion_pairs.png"),
        ("阈值平移 Δ 扫描曲线", "fig_threshold_sweep.png"),
        ("神经模型训练曲线", "fig_curves_nn.png"),
        ("EDA：Train 主类分布", "eda_class_distribution.png"),
        ("EDA：Train 标签共现热力图", "eda_label_cooccurrence.png"),
        ("EDA：SciBERT Token 长度分布", "eda_length_tokens.png"),
    ]
    existing_figs = [(title, fig_dir / fname) for title, fname in fig_specs if (fig_dir / fname).exists()]
    if existing_figs:
        cols = st.columns(2)
        for i, (title, fpath) in enumerate(existing_figs):
            with cols[i % 2]:
                st.markdown(f"**{title}**")
                st.image(str(fpath), width="stretch")

    failure_path = resolve_project_path("outputs/summary/failure_analysis.json")
    if failure_path.exists():
        st.markdown("#### 失败案例画廊与补充审计")
        fa = read_json(failure_path)
        for section_key, section_title in [
            ("top_confused_pairs", "高频混淆学科对 Top-10"),
            ("confused_pairs", "相近学科混淆典型论文"),
            ("formula_sensitive", "公式 keep vs strip 分歧最大论文"),
        ]:
            items = fa.get(section_key, [])
            if isinstance(items, list) and items:
                with st.expander(f"{section_title}（{len(items)} 条）", expanded=False):
                    st.dataframe(pd.DataFrame(items), width="stretch", hide_index=True)

        ret_off = fa.get("retrieval_offtopic")
        if isinstance(ret_off, dict):
            sc = ret_off.get("scibert", {})
            tf = ret_off.get("tfidf", {})
            with st.expander(
                f"20 篇检索人工抽查偏题候选（SciBERT 跨类 {sc.get('cross_class', 0)} / 同学科低词重叠 {sc.get('same_class_low_overlap', 0)}；"
                f"TF-IDF 跨类 {tf.get('cross_class', 0)} / 低词重叠 {tf.get('same_class_low_overlap', 0)}）",
                expanded=False,
            ):
                if sc.get("review_candidates"):
                    st.markdown("**SciBERT 语义检索候选偏题记录**")
                    st.dataframe(pd.DataFrame(sc["review_candidates"][:25]), width="stretch", hide_index=True)
                if tf.get("review_candidates"):
                    st.markdown("**TF-IDF 稀疏检索候选偏题记录**")
                    st.dataframe(pd.DataFrame(tf["review_candidates"][:25]), width="stretch", hide_index=True)

        extras = []
        if isinstance(fa.get("faithfulness"), dict) and fa["faithfulness"].get("n", 0) > 0:
            ft = fa["faithfulness"]
            extras.append(
                f"归因忠实度抽查（n={ft['n']}）：删 Top-5 归因词均值降分 **{ft['top5_mean_drop']:.4f}** vs 随机删 5 词 **{ft['random5_mean_drop']:.4f}**"
            )
        if isinstance(fa.get("author_overlap"), dict):
            ao = fa["author_overlap"]
            extras.append(
                f"作者重叠统计（Test 与 Train 共享作者占比 **{ao['fraction']*100:.1f}%**）："
                f"重叠子集 Macro-AP `{ao['overlap'].get('macro_ap', 0):.4f}` vs 无重叠子集 `{ao['no_overlap'].get('macro_ap', 0):.4f}`"
            )
        for line in extras:
            st.info(line)


def _render_tab_topic_map(query_xy: tuple[float, float] | None = None, query_label: str = "") -> None:
    st.subheader("Train+Val 数学论文 PCA 二维主题图谱")
    fig_path = resolve_project_path("outputs/figures/fig_topic_map.png")
    if fig_path.exists():
        st.image(str(fig_path), caption="SciBERT 嵌入经 Train-only PCA 投影的二维学科主题图谱", width="stretch")
    else:
        st.info("主题图谱 `outputs/figures/fig_topic_map.png` 将在检索索引构建阶段（D9）生成。")

    sample_csv = resolve_project_path("outputs/summary/topic_map_sample.csv")
    if sample_csv.exists():
        import altair as alt

        st.markdown("#### 轻量交互散点图（每类抽样 200 篇，≤ 2,400 点）")
        sdf = pd.read_csv(sample_csv)
        base = (
            alt.Chart(sdf)
            .mark_circle(size=24, opacity=0.65)
            .encode(
                x=alt.X("pc1:Q", title="PC1"),
                y=alt.Y("pc2:Q", title="PC2"),
                color=alt.Color("primary:N", title="主学科"),
                tooltip=["arxiv_id", "primary", "year", "title"],
            )
            .interactive()
        )
        if query_xy is not None:
            qdf = pd.DataFrame(
                [{"pc1": query_xy[0], "pc2": query_xy[1], "note": f"当前查询论文 ({query_label})"}]
            )
            star = (
                alt.Chart(qdf)
                .mark_point(shape="star", size=280, filled=True, color="#111111", stroke="#FFFFFF", strokeWidth=1.2)
                .encode(x="pc1:Q", y="pc2:Q", tooltip=["note"])
            )
            chart = (base + star).properties(height=520)
        else:
            chart = base.properties(height=520)
        st.altair_chart(chart, width="stretch")


def main() -> None:
    st.set_page_config(page_title="MathArXiv-Lens", page_icon="📐", layout="wide")
    st.title(APP_TITLE)
    st.caption(APP_SUBTITLE)

    zh_names = _load_zh_names()
    models = _discover_models()
    if "mal_cache" not in st.session_state:
        st.session_state["mal_cache"] = InferenceCache()
    cache: InferenceCache = st.session_state["mal_cache"]

    if not models:
        st.error(
            "未在 `outputs/models/` 下检测到已训练的本地模型权重。请先运行训练脚本或使用 `python scripts/download_release.py` 拉取 Release 产物。"
        )
        st.info(COMPLIANCE_NOTICE)
        return

    with st.sidebar:
        st.header("模型与分析设置")
        model_labels = []
        for m in models:
            meta = m["meta"]
            tag = "★ " if m["is_rep"] else ""
            ap = meta.get("val_metrics", {}).get("macro_ap")
            ap_str = f" · Val AP {ap:.3f}" if isinstance(ap, (int, float)) else ""
            model_labels.append(f"{tag}{meta.get('model_type')} ({meta.get('text_variant')}){ap_str} [{m['run_id'][-15:]}]")

        sel_idx = st.selectbox("选择本地模型", range(len(models)), format_func=lambda i: model_labels[i])
        sel_model_info = models[sel_idx]
        sel_meta = sel_model_info["meta"]
        st.caption(
            f"Run: `{sel_model_info['run_id']}`  \n"
            f"体积: `{sel_meta.get('weights_mb', 0):.1f} MB` · 参数: `{sel_meta.get('params_m', 0):.2f} M`"
        )

        threshold_delta = st.slider(
            "阈值统一平移 Δ",
            min_value=-0.20,
            max_value=0.20,
            value=0.00,
            step=0.01,
            help="对所有学科的 Val 最优阈值统一平移 Δ：左移更宽松、右移更严格；允许输出为空，保证集合严格单调。",
        )

        labels = list(sel_meta["labels"])
        explain_options = ["自动（最高分学科）"] + [format_label(c, zh_names) for c in labels]
        explain_choice = st.selectbox("归因解释目标学科", explain_options)
        explain_label = None if explain_choice == "自动（最高分学科）" else labels[explain_options.index(explain_choice) - 1]
        enable_explain = st.checkbox("启用原文词级归因高亮", value=True)

        index_opts = _find_index_options(models)
        selected_index = None
        top_k_similar = 5
        if index_opts:
            idx_name = st.selectbox("相似检索模式", ["不检索"] + list(index_opts.keys()), index=1)
            if idx_name != "不检索":
                idx_path, idx_model_dir = index_opts[idx_name]
                selected_index = _cached_index(str(idx_path), idx_model_dir)
                top_k_similar = st.selectbox("返回相似论文条数", [3, 5, 10], index=1)
        else:
            st.caption("相似检索索引尚未构建（MVP 阶段仅启用分类与归因）。")

        st.divider()
        st.info(COMPLIANCE_NOTICE)

    try:
        clf = _cached_classifier(str(sel_model_info["run_dir"]))
    except RuntimeError as exc:
        st.warning(f"GPU 加载异常（{exc}），自动回退至 CPU 实例。")
        clf = _cached_classifier(str(sel_model_info["run_dir"]), device="cpu")

    tab1, tab2, tab3 = st.tabs(TAB_NAMES)

    with tab1:
        mode = st.radio("输入方式", ["粘贴标题 + 摘要", "内置演示样例", "arXiv 编号 / 链接"], horizontal=True)
        input_text: str | None = None
        input_arxiv_id: str | None = None
        source_hint = "paste"

        if mode == "粘贴标题 + 摘要":
            input_text = st.text_area(
                "请输入英文数学论文标题（第一行可选）与摘要",
                height=200,
                placeholder="例如：Global regularity for Navier-Stokes equations...\nWe prove...",
            )
            run_clicked = st.button("开始本地分析", type="primary")
        elif mode == "内置演示样例":
            samples = _load_demo_samples()
            s_idx = st.selectbox(
                "选择内置样例",
                range(len(samples)),
                format_func=lambda i: f"{samples[i].get('id', i+1)} · {samples[i].get('category_tag', '')} — {samples[i]['title'][:65]}",
            )
            chosen = samples[s_idx]
            input_text = f"{chosen['title']}\n{chosen['abstract']}"
            source_hint = "sample"
            if chosen.get("labels"):
                st.caption(f"参考真实标签：`{', '.join(chosen['labels'])}`")
            st.text_area("当前样例原文", value=input_text, height=160, disabled=True)
            run_clicked = st.button("分析该样例", type="primary")
        else:
            input_arxiv_id = st.text_input("输入 arXiv ID 或链接", placeholder="例如 2401.12345 或 https://arxiv.org/abs/2501.00001")
            source_hint = "arxiv_api"
            run_clicked = st.button("拉取并分析", type="primary")

        if run_clicked:
            st.session_state["last_query"] = {
                "text": input_text,
                "arxiv_id": input_arxiv_id,
                "source_hint": source_hint,
            }

        active_q = st.session_state.get("last_query")
        last_result = None
        if active_q is not None:
            try:
                with st.spinner("本地模型分析中..."):
                    result = analyze(
                        text=active_q["text"],
                        arxiv_id=active_q["arxiv_id"],
                        clf=clf,
                        index=selected_index,
                        threshold_delta=threshold_delta,
                        explain_label=explain_label,
                        top_k_similar=top_k_similar,
                        source_hint=active_q["source_hint"],
                        cache=cache,
                        enable_explain=enable_explain,
                    )
            except InvalidInputError as exc:
                st.error(str(exc))
            except ArxivFetchError as exc:
                st.warning(str(exc))
            except Exception as exc:
                st.error(f"推理执行异常：{exc}")
            else:
                last_result = result
                for w in result.get("warnings", []):
                    st.warning(w)
                if result.get("known_paper"):
                    kp = result["known_paper"]
                    st.info(
                        f"本地数据集命中：划分 `{kp['split']}` · 真实主类 `{kp.get('primary', '')}` · "
                        f"真实标签 `{', '.join(kp.get('labels', []))}`"
                    )

                render_prediction_summary(result, zh_names)
                render_score_chart(result, zh_names)
                render_attribution_section(result, zh_names)
                if selected_index is not None:
                    render_similar_papers(result.get("similar", []))
                render_latency_footer(result["latency_ms"])

    with tab2:
        _render_tab_dashboard()

    with tab3:
        query_xy = None
        query_lbl = ""
        if last_result is not None and selected_index is not None and hasattr(selected_index, "project_2d"):
            try:
                q_vec = selected_index.clf.embed([last_result["input"]["raw_text"]])
                query_xy = selected_index.project_2d(q_vec)
                query_lbl = last_result["top1_fallback"]
            except Exception:
                query_xy = None
        _render_tab_topic_map(query_xy=query_xy, query_label=query_lbl)


if __name__ == "__main__":
    main()
