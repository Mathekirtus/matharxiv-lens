# Changelog

All notable changes to `MathArXiv-Lens` will be documented in this file.

## [v0.1-mvp] - 2026-12-28
- 合入 Codex 评估套件（`mal.evaluation`）与三类分类器协议/实现（`mal.models`）。
- 实现 Exp-1 大小写感知 TF-IDF（`lowercase=False`）训练脚本、线性归因（经 `span_map` 精准回映射原文）、统一推理契约（P0-03 单调 `decide` + P1-07/08 三层保大小写缓存）与 Streamlit MVP。
- 完成 Exp-1 训练：Val Macro-AP `keep=0.9031`（25.65 MB）、`strip=0.9032`（23.44 MB），单篇端到端耗时 11.6 ms，45 项测试与 Streamlit `AppTest` 全绿。

## [data-v1] - 2026-12-28
- 搭建 `matharxiv_proj` 环境（PyTorch 2.11+cu128, transformers 5.27.1, gensim 4.4.0, numpy 2.4.6）并验通 `check_env.py` 与 SciBERT Fast Tokenizer。
- 下载并锁定 Kaggle `Cornell-University/arxiv` v318（SHA256 `a12eddb3...`），流式过滤 3,318,391 条元数据产出 822,815 篇数学论文中间表。
- 完成 `CleanResult.span_map` 清洗、大小写感知分词、仅按 Train 冻结 12 类标签、时间划分与跨界修订标记，冻结 `data/processed/papers_v1.parquet`（47,503 篇，25.25 MB，SHA1 `22b4f715...`）。
- 生成 6 张 Train/Val EDA 图表，通过 G1 全部 13 项数据门禁测试。

## [Unreleased]
- 初始化项目骨架、配置文件、`docs/requirements.md`、`docs/interfaces.md`（v1.0）与 `docs/design-decisions.md`。
