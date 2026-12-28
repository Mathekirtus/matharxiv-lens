# Changelog

All notable changes to `MathArXiv-Lens` will be documented in this file.

## [d11-app / Release-RC] - 2026-12-28
- 执行 `v0.9-exp-freeze` 后唯一一次 Test 审计评估（落盘防覆盖锁 `test_eval_audit.json`）与 9 张 D8 分类/三层消融/敏感性图表。
- 合入 Codex 双检索与固定序列遮挡模块（`codex/retrieval-occlusion`）及阶段 5–6 脚本（`codex/stage5-scripts`），全量 79 项测试全绿。
- 构建轻量线上索引 `index_scibert_pca256.npz`（23.70 MB，Label P@5=0.9435）与 `index_tfidf_sparse.npz`（36.96 MB，Label P@5=0.8188），完成 6 基线评测、20 篇检索抽查、10 篇演示样例、50 篇 GPU 归因忠实度（Top-5 降分 0.1354 vs 随机 0.0024）与作者重叠审计。
- 实测固定序列遮挡延迟（SciBERT GPU 698 ms / CPU 4.7 s），通过完整 3-Tab Streamlit `AppTest` 验收，完成 `ARCHITECTURE.md`、`README.md` 与本地 Release 候选项 SHA256 演练。

## [v0.9-exp-freeze] - 2026-12-28
- 完成 D5 Val 损失对照（D-08）：无加权 BCE 全面优于 `pos_weight=clip5`，统一固定 `pos_weight_mode: unweighted`。
- 完成全部 14 组主实验训练（Exp-1 ×2、Exp-2 W2V+TextCNN ×6、Exp-3 `SciBertMultiLabel` ×6），在 Val 上验通评估、三层 LaTeX 消融、延迟测试与出图全链路（46 项测试全绿）。
- 解封 Test 前严格按 Val `Macro-AP` 锁定三类唯一代表权重至 `outputs/summary/release_manifest.json`，打标 `v0.9-exp-freeze` 准备执行唯一一次审计评估。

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
