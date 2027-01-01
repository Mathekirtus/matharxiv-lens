"""Static Chinese UI copy, label names, and compliance notices for MathArXiv-Lens."""

from __future__ import annotations

APP_TITLE = "MathArXiv-Lens · arXiv 数学论文多学科自动分类与相似检索"
APP_SUBTITLE = "本地分类、词级归因与相似论文检索（课程教学演示）"

COMPLIANCE_NOTICE = (
    "**本地模型与口径声明**：所有分类预测、原文归因与相似检索均由本机训练/微调模型完成，"
    "**不调用任何在线大语言模型（LLM）API**。展示数值为**模型置信分数**（未经概率校准），"
    "「超阈值预测」允许输出为空以保证阈值滑块单调性，「最高分学科」仅作辅助参考。"
)

EMPTY_PRED_HINT = "未达到任何学科的判定阈值，最接近的学科为 {top1}。"

RELEASE_HINT = "请按 README 的 Release 说明运行 `python scripts/download_release.py --repo <owner/repo> --tag <tag>`。"

TAB_NAMES = ["📄 单篇分析", "📊 实验对比看板", "🗺️ 学科主题图谱"]

DEFAULT_ZH_NAMES: dict[str, str] = {
    "math.AG": "代数几何",
    "math.AP": "偏微分方程分析",
    "math.CO": "组合数学",
    "math.DG": "微分几何",
    "math.DS": "动力系统",
    "math.FA": "泛函分析",
    "math.GR": "群论",
    "math.NA": "数值分析",
    "math.NT": "数论",
    "math.OC": "优化与控制",
    "math.PR": "概率论",
    "math.ST": "统计理论",
}


def format_label(code: str, zh_names: dict[str, str] | None = None) -> str:
    """Format 'math.AP (偏微分方程分析)' cleanly."""
    mapping = zh_names or DEFAULT_ZH_NAMES
    zh = mapping.get(code)
    return f"{code} ({zh})" if zh and zh != code else code
