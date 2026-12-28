# MathArXiv-Lens 需求规格与验收标准（v1.1）

## 1. 核心研究问题
> 数学论文摘要中的 LaTeX 公式，究竟为学科分类提供了多少有效信息？传统稀疏模型（TF-IDF）、从零训练的神经网络（Word2Vec + TextCNN）和科学领域预训练模型（SciBERT），对这些数学符号的利用能力有何差异？

## 2. 功能范围与边界
### 范围内（必做）
1. **防泄漏数据工程**：基于 Kaggle `Cornell-University/arxiv` 快照（CC0 1.0），记录原始文件版本与 SHA256；仅按 Train（2020–2022）冻结 10–12 个 `math.*` 分支；按首次提交日期划分为 Train（2020–2022）/ Val（2023）/ Test（2024），同时记录 `last_version_date` / `version_count` / `cross_boundary_revision` 支持严格时间敏感性分析；剔除 MSC 分类号泄漏；实现 `keep` / `strip` 双变体与原文字符位置映射 `CleanResult.span_map`。
2. **四组对比实验**：
   - Exp-1：大小写感知 `TF-IDF(lowercase=False, 1–2 gram)` + OvR 逻辑回归（`keep` / `strip`）；
   - Exp-2：仅 Train 训练的 Word2Vec + TextCNN（`keep` / `strip` × 3 种子）；
   - Exp-3：自定义 `SciBertMultiLabel`（`allenai/scibert_scivocab_uncased` + 掩码平均池化，`keep` / `strip` × 3 种子）；
   - Exp-4：三层 LaTeX 消融（L1 全测试集 + L2 双侧未截断子集 + L3 公式密度分组 + 同种子配对差值与配对 bootstrap 95% CI）。
3. **归因与相似检索**：
   - Exp-1 线性系数精确归因 + Exp-2/3 固定 token 序列词级遮挡归因（均经 `span_map` 映射回原文区间）；
   - 线上双模式检索：`index_scibert_pca256.npz`（float16）+ 原始稀疏 `index_tfidf_sparse.npz`（零降维损失），离线 6 基线 P@5 对照 + 20 篇人工抽查。
4. **Streamlit 交互应用**：3 个标签页（单篇分析 / 实验看板 / 主题图谱），严格分离 `predicted`（允许为空、关于 Δ 单调缩小）与 `top1_fallback`（最高分学科），三层独立缓存（保大小写 `raw_text_sha1`），支持 arXiv ID 本地优先 + 联网 8 秒超时回退与完整容错。

### 范围外
- 全文 PDF 解析、公式 OCR、引用图神经网络、定理证明；
- 在线 LLM API 调用、RAG 问答；
- 向量数据库、将 >190 MB 的 `svd.joblib` 打包进 Release。

## 3. 合规与伦理声明
- **全本地推理红线**：所有预测、归因与检索均由本地训练/微调并保存的模型完成，严禁调用任何在线大语言模型 API。
- **非校准分数声明**：界面与报告统一使用「模型置信分数」「最高分学科」，不将 sigmoid 输出解释为校准后的真实概率。
- **数据许可**：仅使用 arXiv 元数据（CC0 1.0 公共领域），不抓取、不分发论文正文 PDF。

## 4. 验收门禁
- `G0`：`pytest -q -m "not gpu and not data and not slow"` 全绿；
- `G1`：`pytest -q tests/test_data.py` 全绿且 `SPLITS_SHA1.txt` 冻结；
- `G2a` / `G2b`：TF-IDF 与神经模型协议、保存重载一致、评估与防覆盖审计单测全绿 + `--smoke` 仅用 Train/Val 跑通；
- `G3a` / `G3b`：推理接口、单调性反例、三层缓存、固定序列遮挡、容错单测与完整前端验收清单通过；
- `G4`：`pytest -q` 全量通过；
- `G5`：候选发布包 SHA256 校验、完整测试、Streamlit 启动与图表复现通过。
