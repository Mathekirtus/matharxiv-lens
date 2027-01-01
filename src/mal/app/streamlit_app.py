"""MathArXiv-Lens Streamlit Web Application (MVP -> Full 3-Tab Interactive System)."""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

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
from mal.app.texts import (
    APP_SUBTITLE, APP_TITLE, COMPLIANCE_NOTICE, DEFAULT_ZH_NAMES, RELEASE_HINT, TAB_NAMES, format_label,
)
from mal.config import resolve_project_path
from mal.data.clean import combine_title_abstract
from mal.inference.api import InferenceCache, analyze
from mal.inference.arxiv_api import ArxivFetchError, fetch_arxiv
from mal.inference.validate import InvalidInputError
from mal.models.loader import load_classifier
from mal.utils import read_json, text_sha1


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
            if run_id in seen or meta.get("is_smoke") or meta.get("is_ablation_pilot"):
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


def _model_labels(models: list[dict[str, Any]]) -> list[str]:
    names = {"scibert": "SciBERT", "textcnn": "TextCNN", "tfidf_lr": "TF-IDF+LR"}
    labels = []
    for model in models:
        meta = model["meta"]
        kind = meta["model_type"]
        star = "★ " if model["is_rep"] else ""
        seed = f" · s{meta['seed']}" if meta.get("seed") is not None else ""
        ap = meta.get("val_metrics", {}).get("macro_ap")
        metric = f" · AP {ap:.3f}" if isinstance(ap, (float, int)) else ""
        labels.append(f"{star}{names.get(kind, kind)} ({meta.get('text_variant', 'keep')}{seed}){metric}")

    counts = Counter(labels)
    seen = Counter()
    for i, label in enumerate(labels):
        if counts[label] > 1:
            seen[label] += 1
            labels[i] = f"{label} #{seen[label]}"
    return labels


def _render_model_details(model: dict[str, Any]) -> None:
    meta = model["meta"]
    st.caption("★ 代表模型 · AP 为验证集 Macro-AP", help=f"运行编号 `{model['run_id']}`")
    st.caption(f"体积 {meta.get('weights_mb', 0):.1f} MB · 参数 {meta.get('params_m', 0):.2f} M")
    summary = resolve_project_path("outputs/summary/experiments_summary.csv")
    if summary.is_file():
        rows = pd.read_csv(summary)
        for row in rows.loc[rows["run_id"] == model["run_id"]].to_dict("records"):
            values = []
            for device in ("gpu", "cpu"):
                ms = row.get(f"latency_{device}_ms_median")
                if pd.notna(ms):
                    values.append(f"{device.upper()} {ms:.1f} ms")
            if values:
                st.caption("延迟中位数 · " + " · ".join(values))


def _load_zh_names() -> dict[str, str]:
    path = resolve_project_path("data/processed/label_config.json")
    if path.exists():
        return dict(read_json(path).get("zh_names", DEFAULT_ZH_NAMES))
    return dict(DEFAULT_ZH_NAMES)


def _load_demo_samples() -> list[dict[str, Any]]:
    path = resolve_project_path("demo_samples/samples.json")
    if path.exists() and (samples := read_json(path)):
        return list(samples)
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
def _cached_index(index_path_str: str, model_run_dir_str: str, device: str = "auto"):
    from mal.retrieval.index import load_retrieval_index

    clf = _cached_classifier(model_run_dir_str, device)
    return load_retrieval_index(index_path_str, clf=clf)


def _find_index_options(models: list[dict[str, Any]]) -> dict[str, tuple[Path, str]]:
    idx_dir = resolve_project_path("outputs/index")
    opts = {}
    # Bind to the same encoder used by scripts/build_indexes.py, even when
    # another run of the same family is selected for classification.
    locked = resolve_project_path("outputs/summary/release_manifest.json").exists()
    for kind, name, filename in [
        ("scibert", "SciBERT 语义检索 (PCA-256)", "index_scibert_pca256.npz"),
        ("tfidf_lr", "TF-IDF 稀疏关键词检索", "index_tfidf_sparse.npz"),
    ]:
        path = idx_dir / filename
        runs = [m for m in models if m["meta"]["model_type"] == kind and (m["is_rep"] or not locked)]
        if path.is_file() and runs:
            best = min(runs, key=lambda m: (-m["meta"].get("val_metrics", {}).get("macro_ap", 0), m["run_id"]))
            opts[name] = (path, str(best["run_dir"]))
    return opts


class _QueryIndex:
    """Share one embedding between retrieval and the map without mutating a shared index."""

    def __init__(self, index, arxiv_id: str | None):
        self.index = index
        self.arxiv_id = arxiv_id
        # The same text pasted manually may legitimately retrieve the paper itself.
        self.index_id = f"{index.index_id}:{arxiv_id}" if arxiv_id else index.index_id
        self.coords = st.session_state.setdefault("query_coords", {})

    def query_text(self, text, top_k, exclude_arxiv_id=None):
        exclude = self.arxiv_id or exclude_arxiv_id
        if not hasattr(self.index, "project_2d"):
            return self.index.query_text(text, top_k=top_k, exclude_arxiv_id=exclude)
        key = (text_sha1(text, preserve_case=True), self.index_id)
        # Reuse the active vector when only the requested hit count changes.
        old_key, vector = st.session_state.get("mal_vector", (None, None))
        if old_key != key:
            vector = self.index.clf.embed([text])
            self.coords[key] = self.index.project_2d(vector)
            st.session_state["mal_vector"] = (key, vector)
        return self.index.query_vector(vector, top_k=top_k, exclude_arxiv_id=exclude)


def _render_tab_dashboard() -> None:
    st.subheader("四组对比实验与三层 LaTeX 消融总览")
    agg_path = resolve_project_path("outputs/summary/experiments_summary_agg.csv")
    ablation_path = resolve_project_path("outputs/summary/latex_ablation_paired.csv")
    fig_dir = resolve_project_path("outputs/figures")

    if agg_path.exists():
        st.markdown("#### 主实验汇总（Val / Test 核心指标）")
        st.dataframe(pd.read_csv(agg_path), width="stretch", hide_index=True)
    else:
        st.info("尚未生成完整多模型汇总表（`outputs/summary/experiments_summary_agg.csv`）。")

    if ablation_path.exists():
        st.markdown("#### Exp-4 三层 LaTeX 公式消融配对差值（keep − strip）")
        st.dataframe(pd.read_csv(ablation_path), width="stretch", hide_index=True)
    else:
        st.info("尚未生成三层消融表（`outputs/summary/latex_ablation_paired.csv`）。")

    fig_specs = [
        ("主指标对比", "fig_compare_bar.png"),
        ("三层 LaTeX 公式消融（全集 / 双侧未截断 / 密度分组）", "fig_latex_ablation_layers.png"),
        ("跨时间边界修订敏感性对照", "fig_revision_sensitivity.png"),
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
    st.subheader("数学论文二维主题图谱（Train + Val）")
    fig_path = resolve_project_path("outputs/figures/fig_topic_map.png")
    if fig_path.exists():
        st.image(str(fig_path), caption="SciBERT 嵌入经 Train-only PCA 投影的二维学科主题图谱", width="stretch")
    else:
        st.info("主题图谱 `outputs/figures/fig_topic_map.png` 尚未生成。")

    sample_csv = resolve_project_path("outputs/summary/topic_map_sample.csv")
    if sample_csv.exists():
        import altair as alt

        st.markdown("#### 交互散点图（每类最多 200 篇）")
        sdf = pd.read_csv(sample_csv, dtype={"arxiv_id": str})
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
                .mark_text(text="★", fontSize=30, color="#E45756", stroke="#FFFFFF", strokeWidth=0.6)
                .encode(x="pc1:Q", y="pc2:Q", tooltip=["note"])
            )
            st.caption(f"★ 当前查询 · 最高分学科 {query_label}")
            chart = (base + star).properties(height=520)
        else:
            st.caption("启用 SciBERT 语义检索并分析论文后，图中将用 ★ 标出当前查询。")
            chart = base.properties(height=520)
        st.altair_chart(chart, width="stretch")


def _run_analysis(run_dir, selected_index, query, **options):
    """Retry a GPU failure once. Only the affected session switches to CPU."""
    device = st.session_state.get("mal_device", "auto")
    while True:
        try:
            clf = _cached_classifier(run_dir, device)
            index = None
            if selected_index:
                try:
                    index = _QueryIndex(_cached_index(*selected_index, device), query.get("arxiv_id"))
                except (OSError, ValueError, KeyError, BadZipFile) as exc:
                    st.warning(f"检索索引或编码器不可用，已停用检索（{exc}）。{RELEASE_HINT}")
            if device == "cpu":
                st.warning("GPU 加载或推理异常，本会话已回退至独立 CPU 实例。")
            if not query:
                return None, None
            result = analyze(text=query["text"], source_hint=query["source"], clf=clf, index=index, **options)
            return result, index
        except RuntimeError as exc:
            if device == "cpu" or not any(
                token in str(exc).lower() for token in ("cuda", "gpu", "cublas", "cudnn", "out of memory", "oom")
            ):
                raise
            device = st.session_state["mal_device"] = "cpu"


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
        st.error(f"未在 `outputs/models/` 下检测到已训练的本地模型权重。{RELEASE_HINT}")
        st.info(COMPLIANCE_NOTICE)
        return

    with st.sidebar:
        st.header("模型与分析设置")
        model_labels = _model_labels(models)
        sel_idx = st.selectbox("选择本地模型", range(len(models)), format_func=lambda i: model_labels[i])
        sel_model_info = models[sel_idx]
        sel_meta = sel_model_info["meta"]
        _render_model_details(sel_model_info)

        threshold_delta = st.slider(
            "阈值统一平移 Δ",
            min_value=-0.20,
            max_value=0.20,
            value=0.00,
            step=0.01,
            help="对所有学科的 Val 最优阈值统一平移 Δ：左移更宽松、右移更严格；允许输出为空。",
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
                selected_index = (str(idx_path), idx_model_dir)
                top_k_similar = st.selectbox("返回相似论文条数", [3, 5, 10], index=1)
        if len(index_opts) < 2:
            st.caption(f"部分检索索引或对应的模型权重缺失。{RELEASE_HINT}")

        st.divider()
        st.info(COMPLIANCE_NOTICE)

    tab1, tab2, tab3 = st.tabs(TAB_NAMES)

    with tab1:
        mode = st.radio("输入方式", ["粘贴标题 + 摘要", "内置演示样例", "arXiv 编号 / 链接"], horizontal=True)
        input_text: str | None = None
        input_arxiv_id: str | None = None
        s_idx = None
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

        # Only an explicit submission activates the currently displayed input.
        # Changing analysis controls leaves it active, editing the input clears it.
        identity = (mode, s_idx, input_text, input_arxiv_id)
        if st.session_state.get("last_query", {}).get("identity") != identity or run_clicked:
            st.session_state.pop("last_query", None)

        result = index = None
        try:
            if run_clicked:
                query = {"identity": identity, "text": input_text, "source": source_hint}
                if input_arxiv_id is not None:
                    with st.spinner("正在查找 arXiv 论文…"):
                        paper = fetch_arxiv(input_arxiv_id)
                    query.update(
                        text=combine_title_abstract(paper["title"], paper["abstract"]),
                        source=paper["source"], arxiv_id=paper["arxiv_id"], paper=paper,
                    )
                st.session_state["last_query"] = query

            active = st.session_state.get("last_query", {})
            if paper := active.get("paper"):
                st.text(paper["title"])
                if paper.get("is_post_2025"):
                    st.info(f"该论文首次提交于 {paper['year']} 年，晚于训练和验证时间段。")
                if known := paper.get("known_paper"):
                    st.info(
                        f"本地数据集命中：划分 `{known['split']}` · 真实主类 `{known['primary']}` · "
                        f"真实标签 `{', '.join(known['labels'])}`"
                    )
                    if known["split"] == "train":
                        st.warning("该论文位于本地训练集中，分类结果仅供参考。")

            with st.spinner("本地模型分析中…"):
                result, index = _run_analysis(
                    str(sel_model_info["run_dir"]), selected_index, active,
                    threshold_delta=threshold_delta, explain_label=explain_label,
                    top_k_similar=top_k_similar, cache=cache, enable_explain=enable_explain,
                )
        except InvalidInputError as exc:
            st.session_state.pop("last_query", None)
            st.error(str(exc))
        except ArxivFetchError as exc:
            st.warning(f"{exc} 请切换到「粘贴标题 + 摘要」手动输入。")
        except (OSError, ValueError, KeyError) as exc:
            st.error(f"本地模型或数据不可用（{exc}）。{RELEASE_HINT}")
        except RuntimeError as exc:
            st.error(f"模型加载或推理失败（{exc}）。{RELEASE_HINT}")

        if result is not None:
            for warning in result["warnings"]:
                if not warning.startswith("所有学科分数均未达到"):
                    st.warning(warning)
            render_prediction_summary(result, zh_names)
            render_score_chart(result, zh_names)
            render_attribution_section(result, zh_names, enabled=enable_explain)
            if index is not None:
                render_similar_papers(result["similar"])
            render_latency_footer(result["latency_ms"])

    with tab2:
        _render_tab_dashboard()

    with tab3:
        query_xy = None
        query_lbl = ""
        if result is not None and index is not None:
            query_xy = index.coords.get((result["input"]["raw_text_sha1"], index.index_id))
            query_lbl = result["top1_fallback"]
        _render_tab_topic_map(query_xy=query_xy, query_label=query_lbl)


if __name__ == "__main__":
    main()
