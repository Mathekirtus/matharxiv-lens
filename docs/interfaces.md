# MathArXiv-Lens 接口契约（v1.0，D2 冻结保护清单）

> 变更规则：冻结后任何字段增删须在 `docs/design-decisions.md` 记录一条决策、版本号 +0.1，并同步更新单元测试。

## 1. 数据集表结构 `data/processed/papers_v1.parquet`

| 列名 | 类型 | 说明 |
| :--- | :--- | :--- |
| `arxiv_id` | str | 不含版本号；全表唯一 |
| `title` | str | 原文（仅归一空白） |
| `abstract` | str | 原文（仅归一空白）；清洗在加载时按变体执行 |
| `text_sha1` | str | 仅用于数据去重：`lower(title + " " + abstract)` 归一空白后 SHA1，全表唯一 |
| `categories_raw` | str | 原始 `categories` 字符串 |
| `primary` | str | 别名归并后第一个类别，且满足 `primary in labels` |
| `labels` | list[str] | 目标类集合内全部类别（含主类），非空 |
| `other_categories` | list[str] | 目标集合外类别 |
| `n_labels` | int | `len(labels)` |
| `first_date` | date | `versions[0].created` 解析出的首次提交日期（划分依据） |
| `last_version_date` | date | `versions[-1].created` 解析出的最后修订日期 |
| `version_count` | int | `len(versions)` |
| `cross_boundary_revision` | bool | Train 晚于 `2022-12-31` 修订，或 Val 晚于 `2023-12-31` 修订 |
| `year` | int | `first_date.year` |
| `split` | str | `train` / `val` / `test` |
| `authors_parsed` | list[str] | 标准化作者名列表（用于作者重叠统计） |
| `has_latex` | bool | 摘要是否含数学环境 |
| `latex_count` | int | 摘要数学环境片段计数（用于 Exp-4 密度分组） |
| `msc_stripped` | bool | 是否命中并剔除了 MSC 分类号文本 |

配套冻结文件（`data/processed/`）：`label_config.json`、`SPLITS_SHA1.txt`、`split_stats.json`、`raw_snapshot_meta.json`。

## 2. 清洗结果与分类器协议

```python
@dataclass(frozen=True)
class CleanResult:
    text: str
    span_map: list[tuple[int, int]]  # len == len(text), 指向原文 [orig_start, orig_end)
    has_latex: bool
    latex_count: int
    msc_stripped: bool

class Classifier(Protocol):
    meta: dict
    labels: list[str]

    def predict_proba(self, texts: list[str]) -> np.ndarray: ...
    def embed(self, texts: list[str]) -> np.ndarray | sp.csr_matrix: ...
    def clean(self, text: str) -> CleanResult: ...
```

## 3. 模型产物与 `meta.json`（v1.1）

产物目录 `outputs/models/{run_id}/`：
- `meta.json`（全部字段为原生 Python 类型，禁止 numpy 标量）
- `config.yaml`
- `history.csv`（神经模型）
- `val_probs.npy`（`[N_val, C]`）
- `weights/`：
  - `tfidf_lr`：`model.joblib`（仅分类 Pipeline，不含 SVD）
  - `textcnn`：`textcnn.pt` + `vocab.json` + `model_arch.json`
  - `scibert`：`hf/`（`config.json`、tokenizer 含 `[MATH]`、`model_arch.json`、`model.safetensors` 完整 fp16 权重）

## 4. 推理接口 `mal.inference.api`

- `decide(scores, thresholds, delta=0.0) -> (predicted, top1_fallback, below_threshold, thresholds_used)`
  - `predicted` 严格满足 `score >= clip(threshold + delta, 0.05, 0.95)`，允许为空；
  - `top1_fallback` 始终为最高分学科；
  - `below_threshold = (len(predicted) == 0)`。
- `analyze(...) -> dict` 返回键：
  `model`, `input`, `scores`, `score_margins`, `top1_fallback`, `top3`, `predicted`, `below_threshold`, `thresholds_used`, `highlights`, `similar`, `known_paper`, `latency_ms`, `warnings`。
- 缓存键一律使用保大小写 `raw_text_sha1`，拆分为分类 `(raw_text_sha1, run_id)`、归因 `(raw_text_sha1, run_id, explain_label)`、检索 `(raw_text_sha1, index_id, top_k_similar)` 三层独立缓存。
