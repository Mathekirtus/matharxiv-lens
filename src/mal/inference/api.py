"""Unified front/backend inference contract: decide(), 3-layer cache, and analyze() (§1.3.4)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from mal.data.clean import combine_title_abstract
from mal.evaluation.thresholds import apply_threshold_delta
from mal.explain.linear import explain_linear
from mal.inference.arxiv_api import ArxivFetchError, fetch_arxiv
from mal.inference.validate import InvalidInputError, split_title_abstract, validate_text_input
from mal.utils import text_sha1, timer_ms, to_native


def decide(
    scores: Mapping[str, float],
    thresholds: Mapping[str, float],
    delta: float = 0.0,
) -> tuple[list[str], str, bool, dict[str, float]]:
    """Separate thresholded predictions from top1_fallback (P0-03, P0-04).

    - `predicted`: strictly `[c for c in sorted_by_score if score[c] >= thr_used[c]]` (MAY be empty).
      Strictly monotonic: delta_1 < delta_2 => set(predicted(delta_2)) <= set(predicted(delta_1)).
    - `top1_fallback`: always the single highest-scoring label (tie-broken lexicographically).
    - `below_threshold`: True iff `len(predicted) == 0`.
    """
    if not scores:
        raise ValueError("scores must be non-empty")

    thr_used = apply_threshold_delta(dict(thresholds), float(delta))
    ordered = sorted(scores.keys(), key=lambda c: (-float(scores[c]), c))
    top1_fallback = ordered[0]
    predicted = [c for c in ordered if float(scores[c]) >= float(thr_used[c])]
    below_threshold = len(predicted) == 0
    return predicted, top1_fallback, below_threshold, thr_used


class InferenceCache:
    """Three-layer independent session cache keyed with case-preserving raw_text_sha1 (P1-07/08)."""

    def __init__(self) -> None:
        self.classify: dict[tuple[str, str], dict[str, Any]] = {}
        self.explain: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        self.retrieve: dict[tuple[str, str, int], list[dict[str, Any]]] = {}

    def clear(self) -> None:
        self.classify.clear()
        self.explain.clear()
        self.retrieve.clear()


def _run_explainer(clf: Any, raw_text: str, label_idx: int, *, top_k: int = 40) -> list[dict[str, Any]]:
    model_type = str(clf.meta.get("model_type", ""))
    if model_type == "tfidf_lr":
        return explain_linear(clf, raw_text, label_idx, top_k=top_k)
    # Neural occlusion explainer (imported lazily so MVP works before occlusion.py exists)
    try:
        from mal.explain.occlusion import explain_occlusion

        return explain_occlusion(clf, raw_text, label_idx, top_k=top_k)
    except ImportError:
        return []


def _check_truncated(clf: Any, clean_text_str: str) -> bool:
    max_len = clf.meta.get("max_len")
    if not max_len:
        return False
    max_len_int = int(max_len)
    model_type = str(clf.meta.get("model_type", ""))
    if model_type == "scibert" and hasattr(clf, "tokenizer"):
        ids = clf.tokenizer(clean_text_str, add_special_tokens=True, truncation=False)["input_ids"]
        return len(ids) > max_len_int
    if model_type == "textcnn":
        from mal.data.tokenize import tokenize

        return len(tokenize(clean_text_str)) > max_len_int
    return False


def analyze(
    text: str | None = None,
    arxiv_id: str | None = None,
    *,
    clf: Any,
    index: Any | None = None,
    threshold_delta: float = 0.0,
    explain_label: str | None = None,
    top_k_similar: int = 5,
    source_hint: str = "paste",
    cache: InferenceCache | None = None,
    enable_explain: bool = True,
    allow_network: bool = True,
) -> dict[str, Any]:
    """Run end-to-end single-paper analysis following docs/interfaces.md §4."""
    if text is None and arxiv_id is None:
        raise InvalidInputError("请提供论文标题与摘要，或提供 arXiv 编号。")

    warnings: list[str] = []
    known_paper: dict[str, Any] | None = None
    resolved_arxiv_id: str | None = None
    source = source_hint
    title = ""
    abstract = ""

    if arxiv_id is not None and str(arxiv_id).strip():
        try:
            fetched = fetch_arxiv(str(arxiv_id), allow_network=allow_network)
        except ArxivFetchError as exc:
            if text is not None and str(text).strip():
                warnings.append(str(exc))
            else:
                raise
        else:
            source = fetched["source"]
            resolved_arxiv_id = fetched["arxiv_id"]
            title = fetched["title"]
            abstract = fetched["abstract"]
            known_paper = fetched["known_paper"]
            if fetched.get("is_post_2025"):
                warnings.append(f"该论文首次提交于 {fetched['year']} 年（训练截止 2022/验证 2023 之后的新论文）。")
            if known_paper and known_paper.get("split") == "train":
                warnings.append("该论文位于本地训练集中，分类结果仅供参考。")
            raw_text = combine_title_abstract(title, abstract)
            _, text_warnings, n_words = validate_text_input(raw_text)
            warnings.extend(text_warnings)
    if not abstract:
        raw_text, text_warnings, n_words = validate_text_input(text)
        warnings.extend(text_warnings)
        title, abstract = split_title_abstract(raw_text)

    raw_hash = text_sha1(raw_text, preserve_case=True)
    run_id = str(clf.meta.get("run_id", "unknown"))
    labels = list(clf.labels)
    base_thresholds = {lbl: float(clf.meta["thresholds"][lbl]) for lbl in labels}

    latency_ms: dict[str, float] = {
        "clean": 0.0,
        "classify": 0.0,
        "explain": 0.0,
        "retrieve": 0.0,
        "total": 0.0,
    }

    with timer_ms() as total_t:
        # 1) Clean + Classify (Layer-1 cache: (raw_text_sha1, run_id))
        cls_key = (raw_hash, run_id)
        if cache is not None and cls_key in cache.classify:
            cached_cls = cache.classify[cls_key]
            scores_dict = dict(cached_cls["scores"])
            truncated = bool(cached_cls["truncated"])
        else:
            with timer_ms() as clean_t:
                clean_res = clf.clean(raw_text)
            latency_ms["clean"] = round(clean_t["ms"], 2)

            with timer_ms() as cls_t:
                probs = np.asarray(clf.predict_proba([raw_text]), dtype=np.float64)[0]
            latency_ms["classify"] = round(cls_t["ms"], 2)

            scores_pairs = sorted(
                ((lbl, float(probs[i])) for i, lbl in enumerate(labels)),
                key=lambda kv: (-kv[1], kv[0]),
            )
            scores_dict = {k: v for k, v in scores_pairs}
            truncated = _check_truncated(clf, clean_res.text)
            if cache is not None:
                cache.classify[cls_key] = {"scores": dict(scores_dict), "truncated": truncated}

        if truncated:
            warnings.append(f"输入长度超过模型上限 max_len={clf.meta.get('max_len')}，末尾部分已被截断。")

        # 2) Threshold decision (ZERO recompute on delta change!)
        predicted, top1_fallback, below_threshold, thr_used = decide(
            scores_dict, base_thresholds, delta=threshold_delta
        )
        score_margins = {lbl: float(scores_dict[lbl] - thr_used[lbl]) for lbl in scores_dict}
        top3 = list(scores_dict.keys())[:3]
        if below_threshold:
            warnings.append(f"所有学科分数均未达到当前判定阈值，最接近学科为 {top1_fallback}。")

        # 3) Attribution (Layer-2 cache: (raw_text_sha1, run_id, target_explain_label))
        target_explain_label = explain_label if explain_label in labels else top1_fallback
        highlights: list[dict[str, Any]] = []
        if enable_explain:
            exp_key = (raw_hash, run_id, target_explain_label)
            if cache is not None and exp_key in cache.explain:
                highlights = list(cache.explain[exp_key])
            else:
                label_idx = labels.index(target_explain_label)
                with timer_ms() as exp_t:
                    highlights = _run_explainer(clf, raw_text, label_idx)
                latency_ms["explain"] = round(exp_t["ms"], 2)
                if cache is not None:
                    cache.explain[exp_key] = list(highlights)

        # 4) Similar paper retrieval (Layer-3 cache: (raw_text_sha1, index_id, top_k_similar))
        similar: list[dict[str, Any]] = []
        if index is not None and top_k_similar > 0:
            index_id = str(getattr(index, "index_id", "default"))
            ret_key = (raw_hash, index_id, int(top_k_similar))
            if cache is not None and ret_key in cache.retrieve:
                similar = list(cache.retrieve[ret_key])
            else:
                with timer_ms() as ret_t:
                    similar = index.query_text(
                        raw_text,
                        top_k=int(top_k_similar),
                        exclude_arxiv_id=resolved_arxiv_id,
                    )
                latency_ms["retrieve"] = round(ret_t["ms"], 2)
                if cache is not None:
                    cache.retrieve[ret_key] = list(similar)

    latency_ms["total"] = round(total_t["ms"], 2)

    return to_native(
        {
            "model": {
                "run_id": run_id,
                "model_type": str(clf.meta.get("model_type", "")),
                "text_variant": str(clf.meta.get("text_variant", "keep")),
            },
            "input": {
                "source": source,
                "arxiv_id": resolved_arxiv_id,
                "title": title,
                "abstract": abstract,
                "raw_text": raw_text,
                "raw_text_sha1": raw_hash,
                "n_words": int(n_words),
                "truncated": bool(truncated),
            },
            "scores": scores_dict,
            "score_margins": score_margins,
            "top1_fallback": top1_fallback,
            "top3": top3,
            "predicted": predicted,
            "below_threshold": below_threshold,
            "thresholds_used": thr_used,
            "explain_label": target_explain_label,
            "highlights": highlights,
            "similar": similar,
            "known_paper": known_paper,
            "latency_ms": latency_ms,
            "warnings": warnings,
        }
    )
