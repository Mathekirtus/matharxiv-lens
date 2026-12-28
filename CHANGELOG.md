# Changelog

All notable changes to `MathArXiv-Lens` will be documented in this file.

## [data-v1] - 2026-12-28
- 搭建 `matharxiv_proj` 环境（PyTorch 2.11+cu128, transformers 5.27.1, gensim 4.4.0, numpy 2.4.6）并验通 `check_env.py` 与 SciBERT Fast Tokenizer。
- 下载并锁定 Kaggle `Cornell-University/arxiv` v318（SHA256 `a12eddb3...`），流式过滤 3,318,391 条元数据产出 822,815 篇数学论文中间表。
- 完成 `CleanResult.span_map` 清洗、大小写感知分词、仅按 Train 冻结 12 类标签、时间划分与跨界修订标记，冻结 `data/processed/papers_v1.parquet`（47,503 篇，25.25 MB，SHA1 `22b4f715...`）。
- 生成 6 张 Train/Val EDA 图表，通过 G1 全部 13 项数据门禁测试。

## [Unreleased]
- 初始化项目骨架、配置文件、`docs/requirements.md`、`docs/interfaces.md`（v1.0）与 `docs/design-decisions.md`。
