# MathArXiv-Lens

基于自然语言处理与预训练微调的 arXiv 数学论文多学科自动分类、归因解释与相似检索系统（《人工智能导论（理工）》课程大作业备选/冲刺项目，以已完工的 `Pneumonia-Aid v1.0.1` 为保底，D10 择优主提交）。

## 核心研究问题

> 数学论文摘要中的 LaTeX 公式，究竟为学科分类提供了多少有效信息？传统稀疏模型（TF-IDF）、从零训练的神经网络（Word2Vec + TextCNN）和科学领域预训练模型（SciBERT），对这些数学符号的利用能力有何差异？

## 项目规划文档

- 完整架构设计与 14 天执行规划（v1.1，已吸收 Codex 审查与技术复核）：[docs/总项目规划书_MathArXiv-Lens.md](docs/总项目规划书_MathArXiv-Lens.md)

## 当前状态

- [x] 项目框架设计与总规划书定稿（v1.1，2026-12-27）
- [ ] D1–D2：环境（含 SciBERT tokenizer）、arXiv 快照过滤与版本锁定、仅按 Train 冻结标签与时间划分（`data-v1`）
- [ ] D3–D4：大小写感知 TF-IDF 基线 + 线性归因 + Streamlit MVP（`v0.1-mvp`）
- [ ] D5–D8：Word2Vec + TextCNN、`SciBertMultiLabel` 微调、Val 验通脚本与选代表权重 → D8 冻结并一次性审计评估 Test（`v0.9-exp-freeze`）
- [ ] D9–D11：SciBERT-PCA256 / 稀疏 TF-IDF 双检索（6 基线 + 20 篇抽查）、固定序列遮挡归因、完整 UI 与失败分析（D10 主提交决策）
- [ ] D12–D14：5–8 页报告 PDF、≤ 85 MB 实操视频、本地演练 → Release 发布（`v1.0`）
