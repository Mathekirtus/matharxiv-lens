# MathArXiv-Lens

基于自然语言处理与科学领域预训练微调的 **arXiv 数学论文多学科自动分类、原文归因解释与相似检索系统**（《人工智能导论（理工）》课程大作业，中山大学数学学院·珠海）。

> **全本地推理声明**：本系统所有分类预测、原文词级归因与相似论文检索均由本机训练/微调并保存的模型完成，**不调用任何在线大语言模型（LLM）API**。界面输出数值为未经概率校准的**模型置信分数**。

---

## 核心研究问题与主要发现

> **数学论文摘要中的 LaTeX 公式，究竟为学科分类提供了多少有效信息？传统稀疏模型（TF-IDF）、从零训练的神经网络（Word2Vec + TextCNN）和科学领域预训练模型（SciBERT），对这些数学符号的利用能力有何差异？**

基于 2020–2024 年 47,503 篇 arXiv 数学论文（12 个高频分支，仅按 Train 冻结标签，按首次提交年份严格划分并经 `v0.9-exp-freeze` 一次性审计评估 Test）：

1. **模型主表对比（Test, n = 6,000, mean ± std）**：

| 实验与模型 | 文本变体 | 种子数 | Test Macro-AP | Test Micro-F1 | Test Macro-F1 | Top-1 主类(辅) | 体积 (MB) | 单篇中位延迟 (GPU / CPU) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp-1** TF-IDF(`lowercase=False`) + LR | `keep` | 1 | `0.9024` | `0.8255` | `0.8279` | `0.8648` | `25.7` | `— / 2.39 ms` |
| **Exp-1** TF-IDF(`lowercase=False`) + LR | `strip` | 1 | `0.9018` | `0.8254` | `0.8272` | `0.8642` | `23.4` | `— / 2.13 ms` |
| **Exp-2** Word2Vec + TextCNN | `keep` | 3 | `0.9023 ± 0.0010` | `0.8290 ± 0.0021` | `0.8310 ± 0.0019` | `0.8582 ± 0.0034` | `25.2` | `1.10 ms / 1.53 ms` |
| **Exp-2** Word2Vec + TextCNN | `strip` | 3 | `0.9006 ± 0.0001` | `0.8286 ± 0.0001` | `0.8305 ± 0.0003` | `0.8539 ± 0.0053` | `24.3` | `1.18 ms / —` |
| **Exp-3** `SciBertMultiLabel` | `keep` | 3 | **`0.9259 ± 0.0013`** | **`0.8509 ± 0.0023`** | **`0.8527 ± 0.0022`** | `0.8663 ± 0.0064` | `220.6` | `9.44 ms / 43.72 ms` |
| **Exp-3** `SciBertMultiLabel` | `strip` | 3 | **`0.9259 ± 0.0019`** | `0.8501 ± 0.0024` | `0.8519 ± 0.0019` | `0.8691 ± 0.0019` | `220.6` | `9.65 ms / —` |

2. **Exp-4 三层 LaTeX 消融核心结论（同种子配对差值 `keep − strip`）**：
   - **Word2Vec + TextCNN 对公式信号最敏感且显著为正**：L1 全集 `ΔMacro-AP = +0.0017`（95% CI `[+0.0005, +0.0029]`），L2 双侧未截断子集 `+0.0015`（`[+0.0003, +0.0026]`）；在 L3 公式密度分组下呈严格单调上升（无公式 `+0.0001` → 低 `+0.0025` → 中 `+0.0040` → 高密度 ≥9 **`+0.0073`**，`ΔMacro-F1 = +0.0118`）。
   - **SciBERT 存在显著截断混杂**：L1 全集 `ΔMacro-AP = +0.0000`（`keep` 截断率 `5.32%` vs `strip` `0.38%`），在 L2 双侧未截断子集（n = 5,681）上回升至 **`+0.0007`**（`ΔMacro-F1 = +0.0016`）；偏微分方程分支 `math.AP` 单类 AP 增益高达 **`+0.0090`**，而超高密度（≥9）因 `uncased` 子词切碎与长度上限回落。
   - **跨时间边界修订敏感性（P0-01）**：剔除 Test 中跨年修订论文（33.7%）后，所有 14 组实验 `Strict-AP` 与全集偏差均在 `±0.001` 以内。

3. **相似论文检索 6 基线对比（Test 查询 → 41,503 篇 Train+Val 库）**：
   - `Random`：`Label P@5 = 0.119` / `Primary P@5 = 0.081`
   - `TF-IDF + SVD(256)`（仅离线）：`0.791` / `0.713`
   - **线上 `Sparse TF-IDF`**（36.96 MB，零降维）：**`0.819`** / `0.735`
   - `TextCNN`：`0.918` / `0.834`
   - `SciBERT (768d)`：`0.942` / `0.849`
   - **线上 `SciBERT + PCA(256, fp16)`**（23.70 MB）：**`0.944`** / `0.848`（KMeans k=12 聚类 ARI `0.838` / NMI `0.835`）

4. **归因与泛化审计**：
   - 固定 token 序列词级遮挡单篇中位延迟：SciBERT GPU **698 ms** / CPU **4.71 s**；TextCNN GPU **6.5 ms** / CPU **25.4 ms**；
   - 50 篇 Test 归因忠实度抽查：删 Top-5 归因词均值降分 **`0.1354`** vs 随机删 5 词 **`0.0024`**（57×）；
   - 未见作者 Test 子集（1,651 篇，占 27.5%）仍保持 **`Macro-AP = 0.9128`**。

---

## 快速复现与启动指南

### 1. 环境准备（Windows PowerShell 7 + E 盘缓存）

```powershell
conda activate E:\conda\envs\matharxiv_proj
Set-Location E:\Various_Project\matharxiv-lens
$env:HF_HOME = "E:\cache\huggingface"
$env:TORCH_HOME = "E:\cache\torch"

python -m pip install -e . --no-build-isolation --no-deps
python scripts/check_env.py
```

### 2. 运行全部门禁测试（G0 / G4）

```powershell
# 快速离线门禁（无需数据集与 GPU）
pytest -q -m "not gpu and not data and not slow"

# 全量测试（含数据冻结 SHA1 与模型重载断言）
pytest -q
```

### 3. 启动 Streamlit 交互应用

```powershell
streamlit run src/mal/app/streamlit_app.py
```

若在新目录复现且尚未本地训练，可通过 Release 候选项脚本恢复代表权重与检索索引并自动校验 SHA256：

```powershell
# 从本地暂存目录（outputs/release_stage）或 GitHub Release 恢复
python scripts/download_release.py --from-local outputs/release_stage
```

### 4. 从原始快照完整复现训练与评估

```powershell
# 1) 流式过滤原始 Kaggle 快照并构建冻结数据集 (data-v1)
python scripts/filter_math.py
python -m mal.data.build_dataset --config configs/data.yaml
python scripts/eda.py

# 2) 运行全部 14 组实验（Exp-1 x2, Exp-2 x6, Exp-3 x6）
pwsh -File scripts/run_all_experiments.ps1 -Stage all

# 3) 仅按 Val 锁定代表权重 -> 打冻结标签 v0.9-exp-freeze -> 唯一一次 Test 审计评估
python scripts/select_release_models.py
python scripts/final_test_eval.py --split test --all-runs

# 4) 构建轻量双检索索引、10 篇演示样例、失败分析与全部图表
python scripts/build_indexes.py
python scripts/export_demo_samples.py
python scripts/failure_analysis.py --faithfulness-n 50
python scripts/make_figures.py --split test

# 5) 打包本地 Release 候选项并写入 SHA256 清单
python scripts/download_release.py --stage-local
```

---

## 文档导航

- 系统架构与模块契约：[ARCHITECTURE.md](ARCHITECTURE.md)
- 冻结接口契约（v1.0）：[docs/interfaces.md](docs/interfaces.md)
- 需求与合规标准：[docs/requirements.md](docs/requirements.md)
- 设计决策与实测回填日志：[docs/design-decisions.md](docs/design-decisions.md)
- 完整 14 天规划书（v1.1）：[docs/总项目规划书_MathArXiv-Lens.md](docs/总项目规划书_MathArXiv-Lens.md)
- 变更日志：[CHANGELOG.md](CHANGELOG.md)

## 许可与数据来源

- 代码许可：MIT（见 [LICENSE](LICENSE)）。
- 元数据来源：Kaggle `Cornell-University/arxiv` v318（CC0 1.0 公共领域，SHA256 记录于 `data/processed/raw_snapshot_meta.json`）。
- 预训练模型：`allenai/scibert_scivocab_uncased`（Apache-2.0，Beltagy et al., EMNLP 2019）。
