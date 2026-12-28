# MathArXiv-Lens 系统架构文档（ARCHITECTURE）

> **目标**：提供可复现、全本地推理、无数据泄漏的 arXiv 数学论文多学科自动分类、原文词级归因解释与语义/稀疏双模式相似检索系统。

## 1. 端到端数据与推理架构

```mermaid
flowchart LR
    A["Kaggle Cornell-University/arxiv v318<br/>(5.45 GB JSONL, CC0 1.0, SHA256锁定)"] --> B["scripts/filter_math.py<br/>单遍流式过滤 + 首/末版本日期解析"]
    B --> C[("E:\\datasets\\arxiv_math\\interim\\math_all.parquet<br/>822,815 篇数学论文")]
    C --> D["mal.data.build_dataset<br/>仅按 Train 冻结 12 类 / 去重 / 按年划分<br/>标记 cross_boundary_revision / 分层抽样"]
    D --> E[("data/processed/papers_v1.parquet<br/>47,503 篇 · 25.25 MB · SHA1 冻结")]
    E --> F1["Exp-1: TF-IDF(lowercase=False) + OvR LR"]
    E --> F2["Exp-2: Train-only Word2Vec + TextCNN"]
    E --> F3["Exp-3: 自定义 SciBertMultiLabel (bf16)"]
    F1 & F2 & F3 --> G[("outputs/models/{run_id}/<br/>meta.json + weights/ + val_probs.npy")]
    G --> H["scripts/select_release_models.py<br/>严格按 Val Macro-AP 锁定代表权重"]
    H --> I["scripts/final_test_eval.py (v0.9-exp-freeze)<br/>一次性 Test 审计 + 三层 LaTeX 消融 + 延迟"]
    I --> J[("outputs/summary/<br/>test_eval_audit.json + CSV/JSON")]
    G --> K["scripts/build_indexes.py<br/>SciBERT-PCA256 (fp16) + 稀疏 TF-IDF (CSR)"]
    K --> L["mal.inference.analyze<br/>分类 + 固定序列归因 + 双检索 + 三层缓存"]
    G --> L
    L --> M["Streamlit 3-Tab 应用<br/>单篇分析 / 实验看板 / 主题图谱"]
```

## 2. 分层依赖边界

依赖严格单向流动：`data → models → training → evaluation / explain / retrieval → inference → app`。

- `app` 仅调用 `mal.inference` 及读取 `outputs/summary/`、`outputs/figures/`、`outputs/index/`，**禁止导入任何训练模块**。
- 所有预测、归因与检索均在本地模型上执行，**绝不调用任何在线大语言模型（LLM）API**。

## 3. 模块职责与对外契约

| 模块 | 职责边界 | 核心入口 / 协议 | 关键防错与防泄漏机制 |
| :--- | :--- | :--- | :--- |
| `mal.data` | 流式过滤、别名归并、仅按 Train 冻结标签、清洗与 `span_map`、大小写感知分词、时间划分与抽样 | `clean_text() -> CleanResult`、`tokenize()`、`build_dataset()`、`load_split()` | `TfidfVectorizer(lowercase=False)` 保留 `[MATH]` 与 `\Delta/\delta`；`span_map` 严格将 `[MATH]` 回映射原文完整公式区间；记录 `cross_boundary_revision` 控制修订泄漏 |
| `mal.models` | 3 类分类器实现与统一保存/加载 | `Classifier` 协议、`load_classifier(run_dir)`、`SciBertMultiLabel` | `SciBertMultiLabel` 显式保存 `model_arch.json` + 完整 fp16 `model.safetensors`，重载 `predict_proba` 与 `embed` 误差 `< 1e-4`；TF-IDF 仅保存分类 Pipeline（不含 SVD） |
| `mal.training` | Sklearn C 网格寻优、Train-only Word2Vec、TextCNN/SciBERT bf16 训练 | `python -m mal.training.train`、`build_linear_warmup_decay_scheduler` | 无加权 BCE（D-08 Val 对照定案）；动态 batch padding + 线性预热/末步归零调度；`--smoke` 仅用 Train/Val 各 64 篇 |
| `mal.evaluation` | 多标签指标、Val 逐类阈值、Exp-4 三层消融、单篇延迟、Test 审计锁与汇总表 | `compute_metrics()`、`tune_thresholds()`、`compute_latex_ablation()`、`write_test_audit()` | 统一 `Macro-AP` 口径；阈值下 F1 严格在纯 `predicted`（允许空预测）上计算；`test_eval_audit.json` 原子排他创建防覆盖 |
| `mal.explain` | TF-IDF 精确线性系数归因 + TextCNN/SciBERT 固定 token 序列词级遮挡归因 | `explain_linear()`、`explain_occlusion()`、`render_highlighted_html()` | 神经遮挡在一次性分词后的固定 token 序列上原地替换 `mask_token_id` / `<unk>`，不改变截断边界；所有原文 HTML 片段强制 `html.escape` 防 XSS |
| `mal.retrieval` | Train-only PCA256 语义索引 + 零降维稀疏 TF-IDF 索引 + 6 基线离线 P@5 评测 | `SciBertPcaIndex`、`TfidfSparseIndex`、`load_retrieval_index()`、`evaluate_six_baselines()` | `allow_pickle=False` 安全反序列化 `.npz`；仅用 Train 拟合 PCA/SVD；生产索引彻底省去 200+ MB `svd.joblib` |
| `mal.inference` | 前后端唯一契约、输入容错、本地优先 arXiv 拉取、三层缓存 | `decide()`、`analyze()`、`InferenceCache`、`fetch_arxiv()` | `predicted` 与 `top1_fallback` 严格分离（Δ 单调缩小）；三层缓存使用保大小写 `raw_text_sha1`，避免 `$L^p$` 与 `$l^p$` 串缓存 |
| `mal.app` | Streamlit 3-Tab 前端（单篇分析 / 实验看板 / 主题图谱） | `streamlit run src/mal/app/streamlit_app.py` | `@st.cache_resource` 缓存权重与索引；GPU 异常自动回退 CPU；滑块 Δ 变动零重算 |

## 4. 关键数据与发布产物保护

- **数据集冻结保护**：`data/processed/papers_v1.parquet`（25.25 MB）由 `SPLITS_SHA1.txt` 与 `tests/test_data.py` 锁定；原始快照哈希锁定在 `raw_snapshot_meta.json`。
- **Test 一次性封存保护**：解封前先由 `scripts/select_release_models.py` 按 Val `Macro-AP` 写入 `release_manifest.json`，再打 `v0.9-exp-freeze` 标签由 `scripts/final_test_eval.py` 执行唯一一次评估并落盘 `test_eval_audit.json`。
- **Release 产物布局**：通过 `scripts/download_release.py` 打包/校验 3 个代表模型压缩包与 2 个轻量 `.npz` 检索索引（总计约 300 MB，全量附 SHA256 校验，不提交大二进制至 Git 仓库）。
