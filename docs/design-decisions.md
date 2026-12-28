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
