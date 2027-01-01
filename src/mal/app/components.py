"""Reusable Streamlit visualization components (score bars, highlights, similar papers)."""

from __future__ import annotations

from html import escape
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from mal.app.texts import EMPTY_PRED_HINT, format_label
from mal.explain.linear import render_highlighted_html


def render_prediction_summary(result: dict[str, Any], zh_names: dict[str, str] | None = None) -> None:
    """Render predicted labels (may be empty) separated cleanly from top1_fallback."""
    predicted = result["predicted"]
    top1 = result["top1_fallback"]
    scores = result["scores"]

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 超阈值预测")
        if predicted:
            badges = " &nbsp; ".join(
                f"`{format_label(lbl, zh_names)}` ({scores[lbl]:.3f})" for lbl in predicted
            )
            st.success(badges)
        else:
            st.warning(EMPTY_PRED_HINT.format(top1=format_label(top1, zh_names)))

    with col2:
        st.markdown("#### 最高分学科")
        st.info(f"**{format_label(top1, zh_names)}** · 模型置信分数 `{scores[top1]:.3f}`")


def render_score_chart(result: dict[str, Any], zh_names: dict[str, str] | None = None) -> None:
    """Render horizontal bar chart of model confidence scores with per-class threshold markers."""
    rows = []
    predicted_set = set(result["predicted"])
    for lbl, sc in result["scores"].items():
        thr = float(result["thresholds_used"][lbl])
        rows.append(
            {
                "label": lbl,
                "display": format_label(lbl, zh_names),
                "score": float(sc),
                "threshold": thr,
                "margin": float(sc - thr),
                "status": "超阈值预测" if lbl in predicted_set else "未达阈值",
            }
        )
    df = pd.DataFrame(rows).sort_values(["score", "label"], ascending=[False, True])
    y = alt.Y(
        "display:N", sort=df["display"].tolist(), title=None,
        axis=alt.Axis(labelLimit=230, labelOverlap=False),
    )
    scale = alt.Scale(domain=[0, 1], nice=False)
    axis = alt.Axis(title="模型置信分数（未经概率校准）", tickCount=5)

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            x=alt.X("score:Q", scale=scale, axis=axis),
            y=y,
            color=alt.Color(
                "status:N",
                scale=alt.Scale(domain=["超阈值预测", "未达阈值"], range=["#E45756", "#4C78A8"]),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            tooltip=[
                alt.Tooltip("display:N", title="学科"),
                alt.Tooltip("score:Q", title="分数", format=".4f"),
                alt.Tooltip("threshold:Q", title="阈值", format=".4f"),
                alt.Tooltip("margin:Q", title="分数与阈值之差", format="+.4f"),
            ],
        )
    )
    ticks = (
        alt.Chart(df)
        .mark_tick(orient="vertical", color="#111111", opacity=1, thickness=2.5, size=21)
        .encode(
            x=alt.X("threshold:Q", scale=scale, axis=axis),
            y=y,
            tooltip=[alt.Tooltip("threshold:Q", title="当前阈值", format=".4f")],
        )
    )
    chart = (bars + ticks).resolve_scale(x="shared", y="shared").properties(height=36 * len(df))
    st.caption("各学科按置信分数降序排列，黑色竖线为平移后的判定阈值。")
    st.altair_chart(chart, width="stretch")


def render_attribution_section(
    result: dict[str, Any], zh_names: dict[str, str] | None = None, *, enabled: bool = True
) -> None:
    """Render XSS-safe original-text attribution highlights + Top-10 positive tokens + LaTeX preview."""
    raw_text = result["input"]["raw_text"]
    highlights = result["highlights"]
    explain_lbl = result.get("explain_label", result["top1_fallback"])

    if enabled:
        st.markdown(f"#### 原文词级归因 · {format_label(explain_lbl, zh_names)}")
    if highlights:
        st.caption("红色表示正贡献，蓝色表示负贡献。颜色越深，归因权重的绝对值越大。")
        st.html(render_highlighted_html(raw_text, highlights))

        pos_items = sorted(
            [h for h in highlights if float(h["weight"]) > 0],
            key=lambda x: -float(x["weight"]),
        )[:10]
        if pos_items:
            top_df = pd.DataFrame(
                [{"原文片段": h["token"], "归因权重": round(float(h["weight"]), 5)} for h in pos_items]
            )
            with st.expander("查看 Top-10 正贡献原文片段", expanded=False):
                st.dataframe(top_df, width="stretch", hide_index=True)
    elif enabled:
        st.info("本次未找到可高亮的原文片段。")

    with st.expander("LaTeX 渲染预览（仅展示原文，不影响模型推理）", expanded=False):
        st.markdown(escape(raw_text, quote=False), unsafe_allow_html=False)


def render_similar_papers(similar: list[dict[str, Any]]) -> None:
    """Render Top-k retrieved similar papers with clickable arXiv links."""
    st.markdown("#### 相似论文推荐")
    if not similar:
        st.info("当前未加载相似检索索引或无相似结果。")
        return
    for rank, item in enumerate(similar, start=1):
        lbls = ", ".join(item.get("labels", []))
        url = item.get("url") or f"https://arxiv.org/abs/{item['arxiv_id']}"
        st.markdown(
            f"**{rank}. [{item['title']}]({url})**  \n"
            f"`{item['arxiv_id']}` · {item.get('year', '')} · 划分 `{item.get('split', '')}` · "
            f"标签 `{lbls}` · 余弦相似度 **{item['score']:.4f}**"
        )


def render_latency_footer(latency_ms: dict[str, float]) -> None:
    """Render step-by-step latency breakdown."""
    st.caption(
        f"耗时明细：清洗 {latency_ms.get('clean', 0):.1f} ms | "
        f"分类 {latency_ms.get('classify', 0):.1f} ms | "
        f"归因 {latency_ms.get('explain', 0):.1f} ms | "
        f"检索 {latency_ms.get('retrieve', 0):.1f} ms | "
        f"总计 {latency_ms.get('total', 0):.1f} ms"
    )
