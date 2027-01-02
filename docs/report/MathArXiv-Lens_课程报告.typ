// MathArXiv-Lens Course Project Report (Typst)
// Target: 6-7 pages main body (strictly within 5-8 pages) + 1 page Appendix (4 mandatory items)

#set document(
  title: "MathArXiv-Lens：基于自然语言处理与预训练微调的 arXiv 数学论文多学科自动分类、归因解释与相似检索系统",
  author: "李健博",
)

#set page(
  paper: "a4",
  margin: (top: 1.85cm, bottom: 1.85cm, left: 1.95cm, right: 1.95cm),
  header: context {
    if counter(page).get().first() > 1 {
      set text(size: 8pt, fill: rgb("#666666"))
      grid(
        columns: (1fr, auto),
        [MathArXiv-Lens · 《人工智能导论（理工）》课程项目报告],
        [中山大学数学学院（珠海） · 李健博（25341056）],
      )
      v(-4pt)
      line(length: 100%, stroke: 0.4pt + rgb("#CCCCCC"))
    }
  },
  footer: context {
    set align(center)
    set text(size: 8.5pt, fill: rgb("#555555"))
    [第 #counter(page).display() 页]
  },
)

#set text(
  font: ("Microsoft YaHei", "SimSun"),
  size: 9.4pt,
  lang: "zh",
  region: "cn",
  fill: rgb("#1A1A1A"),
)

#set par(
  leading: 0.66em,
  spacing: 0.62em,
  justify: true,
)

#set heading(numbering: "1.1 ")
#show heading.where(level: 1): it => {
  v(0.5em)
  set text(size: 11.8pt, weight: "bold", fill: rgb("#1D3557"))
  block(below: 0.42em, {
    it
    v(-3pt)
    line(length: 100%, stroke: 0.7pt + rgb("#CBD5E1"))
  })
}
#show heading.where(level: 2): it => {
  v(0.32em)
  set text(size: 10.1pt, weight: "bold", fill: rgb("#2B4C7E"))
  block(below: 0.28em, it)
}

#show figure.caption: it => {
  set text(size: 8.1pt, fill: rgb("#444444"))
  it
}

#let callout(title, body) = block(
  width: 100%,
  fill: rgb("#F1F5F9"),
  stroke: (left: 2.5pt + rgb("#2B4C7E")),
  inset: (x: 9pt, y: 6pt),
  radius: (right: 3pt),
  above: 0.4em,
  below: 0.45em,
)[
  #text(weight: "bold", fill: rgb("#1D3557"), size: 9.1pt)[#title]
  #h(3pt)
  #text(size: 8.9pt)[#body]
]

#let smalltable(columns, align_spec, header_cells, ..rows) = {
  set text(size: 8.0pt)
  table(
    columns: columns,
    align: align_spec,
    inset: (x: 4.5pt, y: 3.4pt),
    stroke: 0.45pt + rgb("#CBD5E1"),
    fill: (_, y) => if y == 0 { rgb("#1D3557") } else if calc.odd(y) { white } else { rgb("#F8FAFC") },
    ..header_cells.map(c => text(fill: white, weight: "bold")[#c]),
    ..rows.pos(),
  )
}

// ==================== Title Header ====================
#align(center)[
  #text(size: 14.2pt, weight: "bold", fill: rgb("#0F172A"))[
    基于自然语言处理与预训练微调的 arXiv 数学论文多学科自动分类、\
    归因解释与相似检索系统（MathArXiv-Lens）
  ]
  #v(4pt)
  #text(size: 8.8pt, fill: rgb("#475569"))[
    《人工智能导论（理工）》大作业 · 作者：李健博（25341056） · 中山大学数学学院（珠海）2025 级本科生 · 2027 年 1 月
  ]
]
#v(2pt)
#line(length: 100%, stroke: 1.0pt + rgb("#1D3557"))

#callout("摘要与核心研究问题：")[
  arXiv 数学论文高度跨学科且包含大量 LaTeX 数学符号。本文构建全本地推理系统 `MathArXiv-Lens`，围绕核心研究问题展开受控实验：*数学论文摘要中的 LaTeX 公式究竟为学科分类提供了多少有效信息？稀疏词袋模型（TF-IDF）、从零训练的神经网络（Word2Vec + TextCNN）与科学领域预训练模型（SciBERT）对数学符号的利用能力有何差异？* 在按首次提交年份严格划分并冻结的 47,503 篇论文（12 个高频分支）上，SciBERT 取得最优 Test Macro-AP `0.9259`（Macro-F1 `0.8527`），显著优于 TF-IDF（`0.9024`）与 TextCNN（`0.9023`）。三层 LaTeX 消融揭示：TextCNN 是唯一获得统计显著正向公式增益的模型（L1 `ΔMacro-AP = +0.0017`，高公式密度 ≥9 达 `+0.0073`）；而 SciBERT 在全测试集上看似收益为零（`+0.0000`），实则源于 `keep` 变体下 5.32% 对 0.38% 的截断混杂，在双侧未截断子集上回升为 `+0.0007`（偏微分方程分支 `math.AP` 获益 `+0.0090`）。系统同时集成固定 token 序列词级遮挡归因（忠实度 57×）与 SciBERT-PCA256 / 稀疏 TF-IDF 双检索（标签一致 P\@5 达 `0.9435` / `0.8188`），形成完整可复现的交互闭环。
]

// ==================== Chapter 1 ====================
= 项目简介与问题定义

arXiv 数学分区每年新增数万篇预印本，约 19% 的论文同时横跨两个及以上二级分支（如偏微分方程分析 `math.AP` 与概率论 `math.PR`、代数几何 `math.AG` 与数论 `math.NT`）。人工标注不仅耗时，还常遗漏交叉学科标签；而在文献调研阶段，研究者同样需要基于摘要快速定位语义相近的历史工作并理解判别依据。

形式化而言，给定论文标题与摘要原始文本 $x$，多学科自动分类任务旨在预测 12 个高频数学分支上的多热标签向量 $y in {0, 1}^12$，同时面向交互场景输出三项结果：（1）各分支的*模型置信分数*（未经概率校准）与超阈值预测集合 $hat(y)$；（2）映射回原文精确字符区间的词级/公式级归因权重；（3）在 41,503 篇 Train+Val 文献库中按余弦相似度返回的 Top-$k$ 相似论文。

本研究不局限于单一模型调参，而是聚焦数学文本特有的符号表征问题，系统检验三类不同范式模型（TF-IDF 稀疏线性模型、Word2Vec+TextCNN 浅层神经模型、SciBERT 预训练 Transformer）对摘要中 LaTeX 公式的利用差异。*合规声明*：系统全部预测、归因与检索均由本机训练/微调模型离线完成，不调用任何在线大语言模型（LLM）API；界面统一使用“模型置信分数”与“最高分学科”，避免将未经校准的 sigmoid 输出误解为真实概率。

// ==================== Chapter 2 ====================
= 系统设计与工程架构

系统严格遵循单向分层依赖：`data → models → training → evaluation / explain / retrieval → inference → app`。前端 Streamlit 应用仅调用 `mal.inference` 唯一入口并读取冻结汇总产物，不导入任何训练模块。整体工程围绕五项关键防错机制设计：

+ *原文位置映射（`CleanResult.span_map`）*：清洗阶段将 HTML 反转义、空白归一、MSC 分类号剔除与 LaTeX 替换统一封装为 `CleanResult(text, span_map, ...)`，逐字符维护清洗后文本到原始文本 `[orig_start, orig_end)` 的精确区间。在 `strip` 变体下，`[MATH]` 全部 6 个字符均指向原公式的完整起止区间，从源头杜绝高亮错位。
+ *自定义 `SciBertMultiLabel` 保存协议*：SciBERT 主干输出经掩码平均池化（Masked Mean Pooling）接 Dropout 与分类头，同时将池化向量直接复用为 768 维语义检索嵌入。通过显式保存 `model_arch.json` 与完整 fp16 `model.safetensors`（220.6 MB），离线单元测试证实同精度重载后 `predict_proba` 与 `embed` 误差均小于 `1e-4`。
+ *超阈值预测与最高分参考分离*：多标签场景下若在无类超阈值时强制补齐 Top-1，会破坏“阈值升高时预测集合严格单调缩小”的数学性质。`decide()` 将 `predicted`（允许为空）与 `top1_fallback`（永远返回最高分学科）彻底解耦，严格保证 $Delta_1 < Delta_2 arrow.r.double "predicted"(Delta_2) subset.eq "predicted"(Delta_1)$。
+ *轻量双模式检索与三层保大小写缓存*：线上放弃需保存约 200 MB 投影矩阵的 `TF-IDF+SVD`，改用*原始 L2 归一化稀疏 `csr_matrix`*（37.0 MB，零降维损失）与 *Train 拟合的 SciBERT-PCA256 fp16 索引*（23.7 MB）。前端以保大小写的 `raw_text_sha1` 区分 `$L^p$` 与 `$l^p$`，拆分为分类、归因、检索三层独立缓存，拖动阈值滑块 $Delta$ 仅调 `decide()` 零重算。
+ *自动化门禁与容错*：仓库配有 6 个测试套件共 *87 项*自动化测试（涵盖时间防泄漏、SHA1 冻结校验、大小写保留、`span_map` 往返、权重重载、审计锁防覆盖、XSS 转义与 Streamlit `AppTest`），全部通过；前端对空输入、过短/非英文文本、arXiv API 8 秒超时及 GPU OOM 回退 CPU 均提供无崩溃保护。

#figure(
  image("assets/ui_overview_top.png", width: 92%),
  caption: [MathArXiv-Lens Streamlit 前端主界面（单篇分析页）：左侧配置模型、阈值平移 Δ、归因目标与双检索模式；右侧展示超阈值预测、最高分学科与 12 类置信分数条形图（黑色竖线为 Val 最优阈值）。],
)

// ==================== Chapter 3 ====================
= 数据集构建与防泄漏预处理

== 原始快照锁定与时间防泄漏划分
原始数据来自 Kaggle `Cornell-University/arxiv` v318（CC0 1.0 公共领域元数据，`arxiv-metadata-oai-snapshot.json` 体积 5.4463 GB，SHA256 `a12eddb3...` 写入 `raw_snapshot_meta.json`）。流式单遍读取全库 3,318,391 条记录耗时 52.7 秒，零解析错误，过滤出 822,815 篇数学相关论文；随机抽查 20 篇确认 `categories` 首项即为论文主学科。

数据权限严格隔离：*目标类别筛选、词表、Word2Vec、TF-IDF IDF、PCA/SVD 投影与序列长度分位数全部仅在 Train 上确定，严禁触碰 Test*。别名归并 `cs.NA → math.NA`、`stat.TH → math.ST`，排除 `math.MP / math.IT / math.GM / math.HO`。按 `versions[0].created`（首次提交日期，不用 `update_date`）严格切分：Train（2020–2022）、Val（2023）、Test（2024），2025 年及以后完全隔离留作联网泛化演示。在 Train 上统计 12 个候选主类篇数，全部超过 `min_train_primary = 1500` 门槛（最少 `math.GR = 2,503`，最多 `math.AP = 11,607`），无需替换。去重（剔除 12 条重复）并按主类分层抽样（上限 3,000 / 500 / 500，固定种子 2026）后，冻结 `data/processed/papers_v1.parquet`（共 *47,503 篇*，Train 35,503 / Val 6,000 / Test 6,000，25.25 MB，SHA1 `22b4f715...`）。各划分多标签比例稳定在 18.8%–19.0%，含 LaTeX 比例在 54.5%–56.3%。

== 跨界修订控制、MSC 剔除与大小写感知分词
由于 arXiv 快照仅提供最新版摘要，为控制跨年份修订带来的潜在时间泄漏，系统解析 `versions[-1].created` 并标记 `cross_boundary_revision`（Train 晚于 2022 年修订占 *18.8%*，Val 晚于 2023 年占 *35.7%*，Test 晚于 2024 年占 *33.7%*）。主集保留完整样本以避免“偏重一稿定型论文”的选择偏差，并在 Test 评估时同步计算排除跨界修订的严格子集指标。

清洗流程先以正则剔除显式 MSC / AMS 分类号（同时通过单测保护 `Theorem 35`、`$R^3$` 不被误删），再构造两个受控变体：`keep` 保留完整 LaTeX 源码；`strip` 将 `$$...$$`、`$...$`、`\(...\)`、`\[...\]` 及残留宏统一替换为特殊标记 `[MATH]`，并记录 `latex_count` 供公式密度分组。针对 scikit-learn 默认小写化会破坏 `[MATH]` 与 `\Delta / \delta` 的隐蔽缺陷，系统强制 `TfidfVectorizer(lowercase=False)` 并编写大小写感知分词器，保留 `[MATH]`、`\LaTeXMacro` 与单字母数学变量大小写。仅在 Train 上统计 SciBERT token 长度显示，`keep` 的 95 分位数恰好为 *384.9*（超 384 截断率 5.00%，Val 5.73%），而 `strip` 仅 *294.0*（截断率 0.30%，平均 token 膨胀比 1.233×），据此锁定 `max_len = 384` 并证实后续必须开展双侧未截断消融对照。

#grid(
  columns: (1fr, 1fr),
  gutter: 8pt,
  figure(
    image("../../outputs/figures/eda_class_distribution.png", width: 100%),
    caption: [Train 12 个数学分支主类分布：抽样前 vs 抽样后（上限 3,000）。],
  ),
  figure(
    image("../../outputs/figures/eda_length_tokens.png", width: 100%),
    caption: [Train 摘要词数与 SciBERT token 长度分布（`keep` vs `strip`）。],
  ),
)

#figure(
  image("../../outputs/figures/eda_label_cooccurrence.png", width: 54%),
  caption: [Train 12 学科条件共现概率热力图 $P("col" | "row")$，清晰体现 `AP↔PR`、`AG↔NT`、`DG↔AP` 等跨学科关联。],
)

// ==================== Chapter 4 ====================
= 模型路线与受控实验设计

== 四组实验矩阵与统一训练规范
表 1 汇总了全部 4 组受控实验（共 14 次主训练）。所有模型共享同一冻结划分、同一清洗函数与同一主选择指标（Val `Macro-AP`），且 `keep` 与 `strip` 除文本变体外超参完全一致。

#figure(
  smalltable(
    (auto, 1.35fr, auto, auto, 1.35fr),
    (left, left, center, center, left),
    ([实验], [模型与核心配置], [变体], [种子], [对应课程与检验目标]),
    [*Exp-1*], [TF-IDF(`lowercase=False`, 1–2 gram, 200k) + OvR LR（Val 选 $C=4.0$）], [`keep`/`strip`], [1], [实验二/七；稀疏词袋强基线与精确线性归因],
    [*Exp-2*], [Train-only Word2Vec(sg=1, 200d) + TextCNN(k=3/4/5×128, L=256)], [`keep`/`strip`], [3], [实验五/七；浅层局部卷积对数学短语与符号的利用],
    [*Exp-3*], [`SciBertMultiLabel`(`scibert_scivocab_uncased` + 掩码均值池化, L=384)], [`keep`/`strip`], [3], [迁移学习；科学领域预训练语义收益与部署代价],
    [*Exp-4*], [三层 LaTeX 消融（L1 全集 / L2 双侧未截断 / L3 四档密度分组）], [配对差值], [同种子], [核心研究问题：剥离截断混杂后的公式净贡献],
  ),
  caption: [四组受控对比实验矩阵（随机种子统一为 `42, 2026, 7`，共 2 + 6 + 6 = 14 次训练）。],
)

神经模型（Exp-2/3）均在 RTX 5070 8 GB 上以 `AdamW(wd=0.01)`、`bf16` 混合精度与梯度裁剪 `1.0` 训练。为避免正样本加权扭曲分数基准，在 D5 先仅用 Val 对比无加权 BCE 与 `pos_weight=clip5`：无加权 BCE 在 Micro-F1（`0.8375` vs `0.8352`）、Macro-F1（`0.8394` vs `0.8373`）、Top-1 主类（`0.8643` vs `0.8565`）与预测均衡度（各类 top1 标准差 `16.7` vs `25.1`）上全面胜出，故统一锁定*无加权 BCE*。SciBERT 采用动态 batch padding、批大小 16、学习率 `3e-5`（6% 线性预热后线性衰减至 0）、峰值显存 3.96 GB，单组 4 轮耗时 24–33 分钟。

== 六项核心指标、阈值规则与 Test 封存协议
本文正文聚焦 6 项核心指标：（1）*Macro-AP*（`average_precision_score` 各类均值，阈值无关且平等对待大小类，作为主选择指标）；（2）*Micro-F1*（全局纯 `predicted` 多标签预测综合表现）；（3）*Macro-F1*（各类 F1 均值，反映跨分支均衡性）；（4）*Top-1 主类命中率*（最高分学科等于真实 `primary` 的比例，因多标签 BCE 未直接监督主次顺序，仅作辅助参考）；（5）*标签一致 P\@5*（Top-5 相似论文中至少共享一个目标标签的比例）；（6）*单篇延迟与模型体积*（batch=1 预热 10 次、计时 100 次中位数与 P95）。

逐类阈值 $t_c in [0.05, 0.95]$ 仅在 Val 上按单类 F1 最优搜索。解封 Test 前，先严格按 Val `Macro-AP` 锁定三类唯一代表权重（`exp1_tfidf_strip_s42: 0.9032`、`exp2_textcnn_keep_s7: 0.9027`、`exp3_scibert_keep_s7: 0.9264`）写入 `release_manifest.json`，打标 `v0.9-exp-freeze` 后执行*唯一一次* `final_test_eval.py`，原子写入防覆盖审计锁 `test_eval_audit.json`。

// ==================== Chapter 5 ====================
= 实验结果与分析

== 分类主结果与跨界修订敏感性
表 2 与图 5 给出冻结 Test（$n = 6,000$）上的 14 组实验汇总结果。主要观察如下：
- *领域预训练带来显著跃升*：SciBERT（`keep`）取得 Test Macro-AP *`0.9259 ± 0.0013`*、Micro-F1 *`0.8509`*、Macro-F1 *`0.8527`*，相对强基线 TF-IDF（`0.9024` / `0.8279`）与 Word2Vec+TextCNN（`0.9023` / `0.8310`）分别提升约 *+2.35 个百分点 Macro-AP* 与 *+2.2 至 +2.5 个百分点 Macro-F1*。
- *稀疏基线与浅层卷积旗鼓相当*：在强专业术语的数学摘要上，大小写感知 TF-IDF 与从零训练的 TextCNN 在 Macro-AP 上几乎持平（`0.9024` vs `0.9023`），TextCNN 在 Macro-F1 上小幅领先 `+0.0031`，印证了强术语领域稀疏词袋的强基线效应。
- *严格时间防泄漏与作者泛化稳健*：图 6 显示，剔除 Test 中 33.7% 跨界修订论文后，全部 14 组实验的 `Strict-AP` 与全 Test 偏差均控制在 *`±0.001` 以内*，未观察到修订泄漏造成的指标虚高。作者重叠审计进一步表明，Test 中与 Train 共享作者占 72.5%（`Macro-AP = 0.9283`），但完全未见作者的 1,651 篇新作者论文仍保持 *`Macro-AP = 0.9128`*（`Macro-F1 = 0.8428`），证实模型具备跨作者语义泛化能力。

#figure(
  smalltable(
    (1.15fr, auto, auto, auto, auto, auto, auto, auto, auto),
    (left, center, center, right, right, right, right, right, right),
    ([模型], [变体], [种子], [Macro-AP], [Micro-F1], [Macro-F1], [Top-1(辅)], [Strict-AP], [体积 / 延迟(G/C)]),
    [TF-IDF+LR], [`keep`], [1], [`0.9024`], [`0.8255`], [`0.8279`], [`0.8648`], [`0.9021`], [25.7MB / — / 2.4ms],
    [TF-IDF+LR], [`strip`], [1], [`0.9018`], [`0.8254`], [`0.8272`], [`0.8642`], [`0.9012`], [23.4MB / — / 2.1ms],
    [W2V+TextCNN], [`keep`], [3], [`0.9023±.0010`], [`0.8290±.0021`], [`0.8310±.0019`], [`0.8582`], [`0.9023`], [25.2MB / 1.1 / 1.5ms],
    [W2V+TextCNN], [`strip`], [3], [`0.9006±.0001`], [`0.8286±.0001`], [`0.8305±.0003`], [`0.8539`], [`0.9004`], [24.3MB / 1.2ms / —],
    [*SciBERT*], [`keep`], [3], [*`0.9259±.0013`*], [*`0.8509±.0023`*], [*`0.8527±.0022`*], [`0.8663`], [`0.9253`], [220.6MB / 9.4 / 43.7ms],
    [*SciBERT*], [`strip`], [3], [*`0.9259±.0019`*], [`0.8501±.0024`], [`0.8519±.0019`], [`0.8691`], [`0.9264`], [220.6MB / 9.7ms / —],
  ),
  caption: [Test 独立测试集（$n=6,000$）主实验汇总表（均基于 Val 阈值下的纯 `predicted` 口径与 100 次 batch=1 中位延迟）。],
)

#grid(
  columns: (1.06fr, 0.94fr),
  gutter: 8pt,
  figure(
    image("../../outputs/figures/fig_compare_bar.png", width: 100%),
    caption: [三类模型 × 双变体 Test 核心指标对比（含误差棒）。],
  ),
  figure(
    image("../../outputs/figures/fig_revision_sensitivity.png", width: 100%),
    caption: [P0-01 跨界修订敏感性：全 Test vs 无跨界修订子集。],
  ),
)

== Exp-4 三层 LaTeX 公式消融（核心研究发现）
为回答核心研究问题并剥离截断混杂，表 3 与图 7 报告同随机种子配对差值 $Delta = "metric"("keep") - "metric"("strip")$ 及其 1,000 次配对 Bootstrap 95% 置信区间：

#figure(
  smalltable(
    (0.95fr, auto, auto, auto, auto, auto, auto, auto),
    (left, right, right, right, right, right, right, right),
    ([模型], [L1 全集 ΔAP (95% CI)], [L2 未截断 ΔAP (95% CI)], [截断率(K/S)], [无(0)], [低(1–3)], [中(4–8)], [高(≥9)]),
    [TF-IDF+LR], [`+0.0007` (-0.0006, +0.0019)], [`+0.0007` (-0.0006, +0.0019)], [0.0% / 0.0%], [`-0.0020`], [`+0.0013`], [`+0.0033`], [`-0.0018`],
    [*TextCNN*], [*`+0.0017`* (+0.0005, +0.0029)], [*`+0.0015`* (+0.0003, +0.0026)], [5.2% / 2.8%], [`+0.0001`], [`+0.0025`], [`+0.0040`], [*`+0.0073`*],
    [SciBERT], [`+0.0000` (-0.0015, +0.0016)], [`+0.0007` (-0.0007, +0.0021)], [5.3% / 0.4%], [`-0.0009`], [`+0.0016`], [`+0.0012`], [`-0.0002`],
  ),
  caption: [Exp-4 三层 LaTeX 消融配对差值 $Delta "Macro-AP"$ 汇总（L2 双侧未截断子集 SciBERT $n=5,681$，TextCNN $n=5,689$；L3 四档样本量依次为 2,620 / 1,215 / 1,139 / 1,026）。],
)

#figure(
  image("../../outputs/figures/fig_latex_ablation_layers.png", width: 98%),
  caption: [Exp-4 三层 LaTeX 消融三联图：左为 L1 全集与 L2 双侧未截断子集配对差值与 95% CI；中为 L3 四档公式密度趋势；右为 12 个数学分支的 $Delta "AP"$ 分解。],
)

三层拆解清晰揭示了三类架构对数学符号利用机制的本质差异：
+ *Word2Vec + TextCNN 获统计显著且单调增长的公式收益*：L1（`+0.0017`）与 L2（`+0.0015`）95% CI 均严格大于 0；L3 按公式密度从无到高呈严格单调攀升（`+0.0001 → +0.0025 → +0.0040 → +0.0073`，高密度组 `ΔMacro-F1` 更达 *`+0.0118`*）。原因在于 TextCNN 搭配大小写感知分词器将 `\Delta`、`L^p` 等符号作为完整词元学习，3–5 gram 卷积核能直接捕捉“算子记号 + 上下文术语”的局部判别模式。
+ *SciBERT 存在明显的截断混杂与分支分化*：仅看 L1 全集似乎 `keep ≈ strip`（`+0.0000`），但 L2 剔除 `5.32% vs 0.38%` 截断差后，$Delta "Macro-AP"$ 跃升至 `+0.0007`（$Delta "Macro-F1"$ 翻倍至 `+0.0016`）。分学科看，偏微分方程 `math.AP` 因高度依赖拉普拉斯、梯度、Sobolev 范数记号获得高达 *`+0.0090`* 的 AP 增益，`math.NT` 获 `+0.0025`；而在超高公式密度（≥9）和组合/优化分支中，`scibert_uncased` 既抹平了单字母变量大小写，又将复杂 LaTeX 切碎为大量子词、推高截断率，从而抵消了部分收益。
+ *TF-IDF 呈弱正向趋势*：整体 `+0.0007`（CI 跨 0），在中等公式密度（4–8）受益 `+0.0033`，高密度下因高频通用变量稀疏噪声略微回落。

== 相似检索 6 基线对比与速度–体积–精度权衡
图 8 展示了 Test 6,000 篇查询在 41,503 篇 Train+Val 检索库上的 6 基线离线对比：
- *语义检索压倒性领先*：`SciBERT (768d)` 标签一致 P\@5 达 `0.9419`（主类 P\@5 `0.8488`）；线上轻量索引 *`SciBERT + PCA(256, fp16)`*（仅 *23.70 MB*）达 *`0.9435`*（主类 `0.8479`），几乎零压缩损失且略具去噪增益，远超 `Random`（`0.1190`）与 `TextCNN`（`0.9177`）。
- *稀疏矩阵零降维方案优于 SVD*：线上 *`Sparse TF-IDF`*（36.96 MB）标签一致 P\@5 达 *`0.8188`*（主类 `0.7354`），不仅比离线 `TF-IDF + SVD(256)`（`0.7909 / 0.7126`）反高 *+2.8 个百分点*，还彻底免除了打包 200+ MB `svd.joblib` 的存储负担。
- *速度–体积–精度权衡（图 9）*：TF-IDF 与 TextCNN 仅 ~25 MB、单篇 1–2 ms，适合纯 CPU 极速初筛；SciBERT 体积 220.6 MB、GPU 单篇 9.4 ms / CPU 43.7 ms，换来最高分类与检索精度，三者形成清晰的工程部署梯度。

#grid(
  columns: (1.05fr, 0.95fr),
  gutter: 8pt,
  figure(
    image("../../outputs/figures/fig_retrieval_p5.png", width: 100%),
    caption: [相似论文检索 6 基线离线对比（Test → Train+Val 库）。],
  ),
  figure(
    image("../../outputs/figures/fig_speed_vs_score.png", width: 100%),
    caption: [推理延迟（对数轴）、体积（气泡）与 Test Macro-AP 权衡。],
  ),
)

// ==================== Chapter 6 ====================
= 案例分析、可解释性与主题图谱

== 原文词级归因与忠实度验证
图 10 展示了系统对跨学科测试样例 04（`2403.07862`，真实双标签 `math.ST + math.PR`）的固定 token 序列遮挡归因结果：模型以 `0.9982 / 0.4204` 精准命中双标签，并把 `Fisher information`、`censoring models`、`ANOVA decomposition`、`hypothesis test`、`statistical-to-computational gaps` 等核心统计术语高亮为最强正贡献；将 `spiked matrix` 等跨领域偏概率/代数词标为负向抑制。单篇固定序列遮挡实测延迟在 GPU 上仅 *698 ms*（CPU 4.71 s）。在 50 篇 Test 论文的删除忠实度抽查中，遮挡 Top-5 正归因单元导致目标类置信分数平均下降 *`0.1354`*，而随机遮挡 5 个单元仅下降 *`0.0024`*（*57 倍差距*），证实归因忠实反映了模型的真实判别依据。

#figure(
  image("assets/ui_attribution_highlight.jpg", width: 90%),
  caption: [跨学科样例 04（`2403.07862`，`math.ST + math.PR`）在 `SciBERT (keep)` 下的原文词级归因高亮实拍截图。],
)

== 相近学科混淆、公式误导案例与主题图谱
图 11 的混淆矩阵与失败分析表明，SciBERT 的 Top-1 错判高度集中于学术边界本就交叠的相近分支：`math.DG → math.AP`（6.2%，31/500，多为几何测度论与曲率流 PDE，如样例 07 `2401.18074` 极小曲面正则性）、`math.ST → math.PR`（6.0%）与 `math.NT → math.AG`（5.4%，算术几何）。此外，公式密集样例 09（`2410.16966`，含 20 处公式，真实主类 `math.FA`）揭示了一个典型跨模型分歧：该泛函分析论文将嵌入单位球的解析圆盘称为 `variety $V$`，SciBERT 归因高亮显示模型强烈聚焦于 `variety` 与 `$V$` 而误判为代数几何 `math.AG`（`0.930` vs `math.FA 0.200`）；反观稀疏 TF-IDF 凭借 `Drury-Arveson` 与 `multiplier algebra` 等高 IDF 术语准确判为 `math.FA`。图 12 展示 Train+Val 41,503 篇论文的 SciBERT-PCA 二维主题图谱，纯数（AG/NT/GR/CO）、分析几何（AP/DG/FA）、概率统计（PR/ST）与计算优化（NA/OC）自然分团，KMeans（$k=12$）无监督聚类取得 *ARI `0.8377`*、*NMI `0.8351`*。

#grid(
  columns: (0.92fr, 1.08fr),
  gutter: 8pt,
  figure(
    image("../../outputs/figures/fig_confusion_pairs.png", width: 100%),
    caption: [代表模型最高分学科 vs 真实主类行归一化混淆矩阵。],
  ),
  figure(
    image("../../outputs/figures/fig_topic_map.png", width: 100%),
    caption: [Train+Val SciBERT 嵌入 PCA 二维主题图谱（ARI=0.838）。],
  ),
)

== 20 篇相似检索人工抽查与“同学科但偏题”案例
高标签一致 P\@5 仅说明近邻落在相同学科，不能保证研究问题一致。我们对分层抽取的 20 篇 Test 查询（覆盖全部 12 个主类，SciBERT 与 TF-IDF 各 100 条近邻；完整记录见 `docs/retrieval_spotcheck_analysis.md`）逐条核对发现：SciBERT 标签命中 100/100（主类 89/100），TF-IDF 标签命中 89/100（主类 80/100），但两者 Top-5 交集仅 7/100，呈现强互补性。人工复核提炼出 3 条典型的*同学科但具体研究问题偏题*案例与 1 条跨类案例：
+ *介质与几何目标偏移（`math.AP`）*：查询 `2411.16413`（_Stress concentration between two adjacent rigid particles in Navier-Stokes flow_）关心流场狭缝应力集中，SciBERT 第 1 名 `2207.01757`（_A note on asymptotic profiles for the thermoelastic plate system_, `score=0.9932`）虽同属 `math.AP` 连续介质 PDE，但物理介质、边界条件与待证估计完全不同。
+ *修饰关系混淆（`math.GR`）*：查询 `2403.14779`（_Free products of bi-orderable groups_）研究双侧可序群的*自由积*，SciBERT 第 1 名 `2012.03635`（_On endomorphisms of the direct product of two free groups_, `score=0.9745`）研究两个自由群的*直积*自同态——词元高度重合但 `free` 修饰对象不同，直积元素可交换而自由积一般不可交换，构成截然不同的群结构。
+ *假设检验原假设混淆（`math.ST`）*：查询 `2404.09938`（_Testing for homogeneity of several functional variables..._）检验多组函数型变量是否*同分布*，Sparse TF-IDF 第 2 名 `2211.05731`（_An independence test for functional variables..._, `score=0.1949`）检验*独立性*——同分布与独立性在概率论上互不蕴含，共享 `functional variables` 词面仍会造成高分偏题。
+ *跨类词面误吸（`math.NA → math.FA`）*：查询 `2405.00529` 用高阶块 Toeplitz 内加边法数值求解 Gelfand-Levitan-Marchenko 方程，TF-IDF 第 1 名 `2103.14827`（_Block Toeplitz Matrices: Multiplicative Properties_, `math.FA`, `score=0.1444`）仅共享 `Block Toeplitz` 短语而偏离数值反演问题。

#figure(
  image("../../outputs/figures/fig_threshold_sweep.png", width: 82%),
  caption: [代表模型在统一阈值平移 $Delta in [-0.20, +0.20]$ 下的精确率、召回率、F1 与空预测比例扫描曲线（纯 `predicted` 口径）。],
)

// ==================== Chapter 7 ====================
= 总结、局限与改进方向

本文围绕“LaTeX 公式在数学论文分类中的作用差异”完成了从防泄漏数据构建、14 组受控实验、三层公式消融到全本地交互检索系统的完整闭环。实验明确回答了研究问题：科学领域预训练模型 SciBERT 凭语义理解全面领先传统稀疏与浅层神经模型（Test Macro-AP `0.9259`、检索 P\@5 `0.9435`）；公式符号本身确含有效学科信号，在 Word2Vec+TextCNN 上带来统计显著且随公式密度单调递增的增益（高密度 `+0.0073`），但在 `scibert_uncased` 上受子词碎片化与 384 长度截断混杂制约，仅在剔除截断后的未截断子集与 `math.AP` 等强符号分支中显现正向收益。

*已知局限与改进方向*：（1）当前仅基于标题与摘要建模，难以覆盖正文定理与证明细节；（2）按主类上限抽样改变了自然学科先验，部署至自然分布流时需重新评估先验偏移；（3）`scibert_scivocab_uncased` 损失了单字母变量（如 `$L^p$` 与 `$l^p$`）及宏命令大小写，且 384 上限对高公式密度摘要存在 5.3% 截断，后续可升级至大小写敏感的长上下文科学预训练模型（如 `scibert_cased` 或 1024 窗长编码器）；（4）模型输出目前为未校准置信分数，未来可在验证集引入温度缩放或等渗回归实现概率校准；（5）尽管严格敏感性分析证实跨界修订对当前指标影响极小（`< 0.001`），后续若获取历史首版快照可进一步消除最新版摘要修订残余风险。

// ==================== Appendix (Not counted in main body 5-8 pages) ====================
#pagebreak()
#set heading(numbering: none)

= 附录：项目信息与可复现清单

== 附录 1：代码仓库、复现步骤与 Release 产物
- *公开代码仓库*：`https://github.com/Mathekirtus/matharxiv-lens`（含完整源码、87 项自动化测试、冻结数据索引与复现文档 `README.md`、`ARCHITECTURE.md`；里程碑标签 `data-v1`、`v0.1-mvp`、`v0.9-exp-freeze`、`v1.0`）。
- *本地一键复现命令*（PowerShell 7，Python 3.11 + `E:\conda\envs\matharxiv_proj`）：
  - 全量门禁测试：`pytest -q`（87 passed，0 failed）
  - 恢复并校验 Release 权重与索引：`python scripts/download_release.py --from-local outputs/release_stage`（或 `--repo Mathekirtus/matharxiv-lens --tag v1.0`）
  - 启动交互应用：`streamlit run src/mal/app/streamlit_app.py`
- *Release `v1.0` 附件与 SHA256 校验清单*（总计约 290.6 MiB，记录于 `outputs/summary/release_manifest.json`）：

#smalltable(
  (1.15fr, auto, 1.9fr),
  (left, right, left),
  ([发布文件名], [体积 (MB)], [SHA256 指纹]),
  [`exp3_scibert_best.tar.gz`], [203.11], [`6af769d92fb2d3c915122d356a84e83490243287daf58bcef360fa84f8b65d6d`],
  [`exp2_textcnn_best.tar.gz`], [23.01], [`066f96edeac0c09c7f0aa7c344ad7ce0194037576aa14bc8e174660963ce8dbe`],
  [`exp1_tfidf_best.tar.gz`], [17.94], [`32ad373026d05d726681cdb338a955c45049b43c4dd8bc455977d9f9dc0ca6a3`],
  [`index_scibert_pca256.npz`], [23.70], [`c50c2df293ac60e5aeb07cde454901da98ded4cb392407e7bbb8613335d22aab`],
  [`index_tfidf_sparse.npz`], [36.96], [`b47ad06bb4fe4eb941cdaed0c74faeba657c60878f9cd3ff04b8fee7dd800f06`],
)

== 附录 2：AI 工具使用说明
- *使用工具与场景*：在项目规划复核、模块代码编写与单元测试完善、文档排版润色阶段使用了 AI 编程与写作辅助工具。
- *人工核验与科研诚信声明*：所有代码均经审阅并在本机 RTX 5070 实机执行训练、87 项自动化测试与浏览器界面核验；报告与图表中出现的全部数字均由脚本直接从 `outputs/summary/` 与冻结 Test 审计结果生成，不存在任何虚构或篡改数据；系统运行时完全离线本地推理，绝不调用任何在线大语言模型 API。

== 附录 3：成员贡献说明
- *单人成组（100%）*：李健博（学号：`25341056`，中山大学数学学院·珠海）承担本项目 100% 全部工作，包括选题与核心研究问题设计、数据防泄漏划分、14 组模型训练与三层消融分析、归因与双模式检索实现、Streamlit 交互前端开发、自动化测试、视频演示与课程报告撰写。

== 附录 4：数据与开源参考来源及许可
+ *数据集*：Kaggle `Cornell-University/arxiv` Snapshot v318（更新于 2026-12-26，CC0 1.0 公共领域许可，仅使用标题、摘要与分类等元数据；原始文件大小 5,847,912,248 字节，SHA256 `a12eddb3f32a4785840825ab3303ca486ba9d37aa51ea0d74e320b0f8737b8ef`）。
+ *预训练模型*：`allenai/scibert_scivocab_uncased`（Apache-2.0 许可；Beltagy, I., Lo, K., & Cohan, A. _SciBERT: A Pretrained Language Model for Scientific Text_, EMNLP 2019）。
+ *核心开源框架*：PyTorch 2.11.0（BSD-3-Clause）、HuggingFace Transformers 5.27.1 & Safetensors 0.8.0（Apache-2.0）、scikit-learn 1.9.1（BSD-3-Clause）、gensim 4.4.0（LGPL-2.1）、Streamlit 1.69.0 & Altair 6.4.0（Apache-2.0）、本项目代码采用 MIT 许可。
