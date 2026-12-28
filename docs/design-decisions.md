# MathArXiv-Lens 设计决策日志（Design Decisions）

> 持续追加。凡冻结后修改接口、数据划分策略、损失函数或实验超参，均在此记录编号、结论、理由与实测证据。

| 编号 | 决策项 | 结论 | 理由摘要 | 报告去向 |
| :--- | :--- | :--- | :--- | :--- |
| D-01 | 环境与红线 | 克隆 `matharxiv_proj`（Python 3.11 + PyTorch 2.11+cu128）；缓存落 E 盘；全本地推理不调用在线 LLM API | 实机 GPU 已验证；护 C 盘；严守课程红线 | §2、§4 |
| D-02 | 时间划分 | 2020–2022 Train / 2023 Val / 2024 Test（按 `versions[0].created`） | 防止同系列/同期论文跨集；不用 `update_date` | §3 |
| D-03 | 目标学科 | **仅按 Train** 冻结 10–12 个高频 `math.*` 类（`min_train_primary=1500` + 确定性替换/并列规则） | 杜绝 Test 参与任务定义（P0-02） | §3 |
| D-04 | 多标签与主学科口径 | 保留 `primary ∈ 目标集` 的多热标签；界面称「最高分学科」「模型置信分数」，主类命中率仅作辅助指标 | 多标签 BCE 不监督主次顺序且未校准概率（P0-04） | §3、§4 |
| D-05 | 清洗与 LaTeX 变体 | 全变体先剔 MSC 防泄漏；`keep` vs `strip`（替换为 `[MATH]` 特殊 token） | 消除显式标签泄漏；构造核心公式消融 | §3、§4 |
| D-06 | 去重与抽样 | `arxiv_id` 与小写 `text_sha1` 去重（与在线保大小写 `raw_text_sha1` 分离）；每主类上限 3000/500/500 | 兼顾 14 天算力与类平衡；防止推理缓存大小写碰撞（P1-08） | §3 |
| D-07 | 大小写感知分词与 W2V | `TfidfVectorizer(lowercase=False)`；分词器保留 `[MATH]` 与 `\LaTeXMacro` 大小写；W2V 仅用 Train 训练 | 修复 `[MATH]` 被压成 `[math]` 拆碎的真 bug（P1-01） | §3、§4 |
| D-08 | 损失加权与主指标 | 主指标统一为 `Macro-AP`（`average_precision_score`）；D5 在 Val 对比无加权 BCE vs `pos_weight` clip=5 后定案 | 避免 `pos_weight` 扭曲小类分数基准；统一 AP 口径 | §4 |
| D-09 | 阈值与输出分离 | Val 逐类寻优 F1；**`predicted`（可为空）与 `top1_fallback` 严格分离**；纯 `predicted` 算 F1 | 修复强制 Top-1 破坏集合单调性的数学矛盾（P0-03） | §4、§5 |
| D-10 | 自定义 SciBERT 保存 | `SciBertMultiLabel`（`allenai/scibert_scivocab_uncased` + 掩码平均池化）显式保存 `model_arch.json` + 完整 fp16 `safetensors` | 防止重载丢失自定义池化分类头（P1-06）；`cased` 降级可选 | §2、§4 |
| D-11 | 课内神经模型 | 主线 Word2Vec + TextCNN；BiLSTM / DistilBERT 降级可选 | 局部 n-gram 术语敏感、训练快，保证冲刺聚焦 | §4 |
| D-12 | 多种子与吞吐实测 | 神经模型 3 种子；D6 用预热 10 batch 后稳定吞吐估算并由首轮验证回填 | 避免 64 篇冒烟误估整轮耗时 | §4 |
| D-13 | 产物发布与代表权重 | Test 解封前按 Val `Macro-AP` 固定唯一代表权重写入 `release_manifest.json`（含 SHA256）；小程序仅传 PDF + MP4 | 杜绝看 Test 挑权重（P1-11）；适配无 `.zip` 与 100 MB 限制 | §2、附录 |
| D-14 | 归因解释 | TF-IDF 线性系数归因；神经模型在固定 token 序列上原地遮挡 | 不改变截断边界、零额外黑盒依赖（P1-12） | §2、§6 |
| D-15 | 双模式检索与图谱 | 线上 SciBERT-PCA256（float16, ~21 MB）+ **原始稀疏 TF-IDF**（~15–25 MB，零降维损失，省掉 200+ MB `svd.joblib`）；离线 6 基线 + 20 篇人工抽查；图谱默认静态 PCA | 解决 SVD 体积超标（P1-04）并大幅提升检索分析深度 | §2、§5 |
| D-16 | 原文字符位置映射 | `clean_text` 返回 `CleanResult(text, span_map, ...)`，`[MATH]` 指向原文完整公式区间 | 从源头解决 `strip` 后高亮错位（P1-05） | §2、§3 |
| D-17 | 跨界修订与评估审计 | 记录 `last_version_date`/`version_count` 做严格无跨界修订敏感性对照；Test 写入 `test_eval_audit.json` 防覆盖锁；原始快照留 SHA256 | 控制 arXiv 最新版摘要修订泄漏并锁定复现闭环（P0-01、P1-09、P1-10） | §3、§4 |

---

## 实测回填记录（施工期间追加）

### D1–D2 数据冻结实测回填（2026-12-28）
- **环境依赖（R-04）**：克隆 `E:\conda\envs\matharxiv_proj`（Python 3.11.18、`torch 2.11.0+cu128`、RTX 5070 Laptop 8 GB + bf16 验通）；`gensim 4.4.0` 经 `--dry-run` 验证**未降级** `numpy 2.4.6` / `scipy 1.17.1`，正式启用 **Plan A（gensim Word2Vec）**；`transformers 5.27.1`、`streamlit 1.69.0`、`pyarrow 26.0.1`、`allenai/scibert_scivocab_uncased` Fast Tokenizer（vocab=31,090）均已在 D1 验通。
- **原始快照锁定（P1-10）**：Kaggle `Cornell-University/arxiv` v318（更新于 `2026-12-26`，CC0 1.0），`arxiv-metadata-oai-snapshot.json` 大小 **5,847,912,248 字节（5.4463 GB）**，SHA256 `a12eddb3f32a4785840825ab3303ca486ba9d37aa51ea0d74e320b0f8737b8ef`；流式过滤 3,318,391 行耗时 52.71 秒，零解析错误、零缺日期，保留 822,815 篇数学相关论文；20 篇抽查（`outputs/summary/primary_spotcheck_20.json`）确认 `categories` 首项为主类。
- **仅按 Train 冻结标签（D-03 / P0-02）**：2020–2022 Train 上全部 12 个候选分支均超过 `min_train_primary = 1500`（最少 `math.GR = 2,503`，最多 `math.AP = 11,607`），无需替换，12 类按字典序冻结至 `data/processed/label_config.json`。
- **数据集规模与体积（R-07）**：`data/processed/papers_v1.parquet` 共 **47,503 篇**（Train 35,503 / Val 6,000 / Test 6,000），文件体积 **25.253 MB**（< 50 MB 上限，直接纳入 Git 跟踪），SHA1 `22b4f71503924bde2f1e77d1a5ef1f99aecc4ea6`。多标签比例 Train 19.0% / Val 18.8% / Test 19.0%；含 LaTeX 比例 Train 54.5% / Val 55.3% / Test 56.3%。
- **跨界修订控制（D-17 / P0-01）**：在 Train/Val 基础上，对 Test（2024）同步按 `last_version_date > 2024-12-31` 标记 `cross_boundary_revision`，实测跨界修订比例为 Train **18.8%**（6,672 篇）、Val **35.7%**（2,142 篇）、Test **33.7%**（2,020 篇），为 D8 严格无跨界修订敏感性对照提供直接依据。
- **长度分位数与截断混杂（R-10 / P1-02）**：仅在 Train 测得 SciBERT token 长度 `keep` P50=172 / **P95=384.9**（>384 截断率 5.00%，Val 5.73%），`strip` P50=146 / **P95=294.0**（>384 截断率 0.30%，Val 0.35%），平均 token 膨胀比 1.233x；因此正式锁定 `max_len = 384`，并确认 Exp-4 必做 L2 双侧未截断子集对照。

### D5 Val 损失对照定案（D-08，2026-12-28）
- 在 `exp2_textcnn_keep`（seed=42）上仅用 Val 对比无加权 BCE 与 `pos_weight=clip5`：
  - **无加权 BCE**：Val Macro-AP `0.9020`、Micro-F1 **`0.8375`**、Macro-F1 **`0.8394`**、Top-1 主类 **`0.8643`**，平均输出分数 `0.0942`（贴近真实正例先验 ~0.10），Val 阈值区间 `[0.20, 0.48]`，`top1_fallback` 各类预测数标准差 `16.7`（470–522）。
  - **`pos_weight=clip5`**：Val Macro-AP `0.9027`（+0.0007），但 Micro-F1 `0.8352`（−0.0023）、Macro-F1 `0.8373`（−0.0021）、Top-1 主类 `0.8565`（−0.0078），分数被整体抬高（均值 `0.1369`，阈值区间 `[0.53, 0.85]`），`top1_fallback` 各类标准差增至 `25.1`（462–556）。
- **结论**：固定 `configs/base_nn.yaml` 中 `pos_weight_mode: unweighted`，全部 Exp-2 与 Exp-3 共用。

### D6–D8 训练吞吐与 Val 代表权重定案（D-12、D-13，2026-12-28）
- **Exp-2 W2V+TextCNN（6 组）**：Train-only gensim Word2Vec（sg=1, 200d, 10 epochs）约 26–30 秒/组，词表覆盖率 100%；RTX 5070 bf16 训练 4 秒/轮，第 4–5 轮早停，单组总计 ~1.35 分钟，体积 24.3–25.2 MB；Val Macro-AP `keep` `0.9012 / 0.9010 / 0.9027`、`strip` `0.9008 / 0.9006 / 0.9009`。
- **Exp-3 `SciBertMultiLabel`（6 组，D-12）**：动态 batch padding + bf16 + batch=16 + `max_len=384`；`keep` 预热 10 batch 后稳态吞吐 **76.4–76.9 samples/s**（首轮 485–488 秒，4 轮共 ~33.1 分钟）；`strip` 稳态吞吐 **87.1–108.5 samples/s**（首轮 343–429 秒，4 轮共 24.1–27.0 分钟）；峰值显存 **3,910–3,963 MB**（远低于 8 GB 上限），fp16 完整权重体积 **220.60 MB**；Val Macro-AP `keep` `0.9249 / 0.9241 / 0.9264`、`strip` `0.9259 / 0.9246 / 0.9245`。
- **Val 固定代表权重（D-13 / P1-11，解封 Test 前完成）**：
  - Exp-1：`exp1_tfidf_strip_s42_20261228-153044`（Val Macro-AP `0.9032`）
  - Exp-2：`exp2_textcnn_keep_s7_20261228-155607`（Val Macro-AP `0.9027`）
  - Exp-3：`exp3_scibert_keep_s7_20261228-173713`（Val Macro-AP `0.9264`）

### D8–D11 Test 审计、三层公式消融、检索与遮挡实测回填（2026-12-28）
- **Test 一次性审计评估（`v0.9-exp-freeze`，`outputs/summary/test_eval_audit.json`）**：
  - Exp-1 TF-IDF：`keep` Test Macro-AP `0.9024` / Macro-F1 `0.8279`（CPU 中位延迟 `2.39 ms`）；`strip` `0.9018` / `0.8272`（`2.13 ms`）。
  - Exp-2 W2V+TextCNN（3 种子）：`keep` Test Macro-AP `0.9023 ± 0.0010` / Macro-F1 `0.8310 ± 0.0019`（GPU `1.10 ms` / CPU `1.53 ms`）；`strip` `0.9006 ± 0.0001` / `0.8305 ± 0.0003`。
  - Exp-3 `SciBertMultiLabel`（3 种子）：`keep` Test Macro-AP **`0.9259 ± 0.0013`** / Macro-F1 **`0.8527 ± 0.0022`**（GPU `9.44 ms` / CPU `43.72 ms`）；`strip` **`0.9259 ± 0.0019`** / `0.8519 ± 0.0019`。
  - **跨界修订敏感性（P0-01）**：排除 Test 中 33.7% 跨界修订样本后的 `Strict-AP` 与全 Test 偏差均在 `±0.001` 内，未见修订泄漏虚高。
- **Exp-4 三层 LaTeX 消融核心发现（P1-02 / R-10）**：
  - **W2V+TextCNN**：统计显著正增益（L1 `ΔMacro-AP = +0.0017`, 95% CI `[+0.0005, +0.0029]`；L2 双侧未截断 `+0.0015`, `[+0.0003, +0.0026]`），且随公式密度严格单调增长（无 `+0.0001` → 低 `+0.0025` → 中 `+0.0040` → 高密度 ≥9 **`+0.0073`** / `ΔMacro-F1 = +0.0118`）。
  - **SciBERT**：L1 全集 `ΔMacro-AP = +0.0000`（95% CI `[-0.0015, +0.0016]`），但 L2 去除 `keep 5.32% vs strip 0.38%` 截断混杂后升至 **`+0.0007`**（`ΔMacro-F1 = +0.0016`）；`math.AP` 单分支 AP 获益达 **`+0.0090`**，而高密度（≥9）受 `uncased` 符号切碎与截断影响回落至 `-0.0002`。
  - **TF-IDF+LR**：L1/L2 `+0.0007`（95% CI `[-0.0006, +0.0019]`，跨零）。
- **双模式检索与 6 基线 P@5（D-15 / P1-04）**：
  - 线上 `index_scibert_pca256.npz`（**23.70 MB**）标签一致 P@5 **`0.9435`** / 主类 P@5 `0.8479`（与 768 维原向量 `0.9419 / 0.8488` 基本零压缩损失）；
  - 线上 `index_tfidf_sparse.npz`（**36.96 MB**，零降维）标签一致 P@5 **`0.8188`** / 主类 P@5 `0.7354`，较离线 `TF-IDF+SVD(256)`（`0.7909 / 0.7126`）反超 +2.8%，同时省去 200+ MB `svd.joblib`；
  - `Random` 下限 `0.1190 / 0.0812`，`TextCNN` `0.9177 / 0.8344`；Train+Val 41,503 篇 KMeans（k=12）聚类 **ARI `0.8377` / NMI `0.8351`**。
- **固定序列遮挡归因与忠实度（D-14 / P1-12）**：
  - 单篇实测延迟：SciBERT GPU 中位数 **698.0 ms** / CPU **4,705.6 ms**（均低于 R-06 10 秒阈值）；TextCNN GPU **6.5 ms** / CPU **25.4 ms**；
  - 50 篇 Test 归因删除忠实度抽查：删 Top-5 归因词均值降分 **`0.1354`** vs 随机删 5 词仅 **`0.0024`**（57× 差距）；
  - 作者重叠审计：Test 与 Train 共享作者占 72.5%（`Macro-AP = 0.9283`），未见作者子集（1,651 篇）仍达 **`Macro-AP = 0.9128`**。
