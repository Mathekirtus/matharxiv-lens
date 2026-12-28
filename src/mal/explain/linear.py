"""Exact linear coefficient attribution for TF-IDF + OvR Logistic Regression (P1-05)."""

from __future__ import annotations

import html
from collections import defaultdict
from typing import Any

import numpy as np

from mal.data.tokenize import tokenize_with_spans


def _dedup_non_overlapping_highlights(
    raw_text: str,
    raw_weights: dict[tuple[int, int], float],
    label: str,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Resolve overlapping raw spans deterministically and return sorted non-overlapping highlights."""
    items = [
        (s, e, float(w))
        for (s, e), w in raw_weights.items()
        if 0 <= s < e <= len(raw_text) and abs(float(w)) > 1e-12
    ]
    # Keep strongest non-overlapping spans first when resolving overlaps
    items.sort(key=lambda x: (-abs(x[2]), x[0], x[1]))
    chosen: list[tuple[int, int, float]] = []
    for s, e, w in items:
        if any(not (e <= cs or s >= ce) for cs, ce, _ in chosen):
            continue
        chosen.append((s, e, w))
        if top_k is not None and len(chosen) >= top_k:
            break

    chosen.sort(key=lambda x: x[0])
    return [
        {
            "start": int(s),
            "end": int(e),
            "token": raw_text[s:e],
            "weight": float(w),
            "label": str(label),
        }
        for s, e, w in chosen
    ]


def explain_linear(
    clf: Any,
    raw_text: str,
    label_idx: int,
    top_k: int | None = 40,
) -> list[dict[str, Any]]:
    """Compute exact TF-IDF * LR-coef token attributions mapped to raw character intervals."""
    if not raw_text or not raw_text.strip():
        return []

    label = str(clf.labels[label_idx])
    clean_res = clf.clean(raw_text)
    if not clean_res.text:
        return []

    tok_spans = tokenize_with_spans(clean_res.text)
    if not tok_spans:
        return []

    vec = clf.vectorizer.transform([clean_res.text])
    vocab: dict[str, int] = clf.vectorizer.vocabulary_
    estimator = clf.classifier.estimators_[label_idx]
    coef = np.asarray(estimator.coef_, dtype=np.float64).ravel()

    # Map feature_idx -> tf-idf value for active non-zero features
    active_tfidf = {int(col): float(val) for col, val in zip(vec.indices, vec.data)}

    # Count occurrences of each unigram / bigram in token stream so feature contribution distributes cleanly
    tokens = [t for t, _, _ in tok_spans]
    uni_positions: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(tokens):
        uni_positions[t].append(i)

    bi_positions: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for i in range(len(tokens) - 1):
        bi_positions[f"{tokens[i]} {tokens[i + 1]}"].append((i, i + 1))

    token_scores = np.zeros(len(tokens), dtype=np.float64)

    for term, positions in uni_positions.items():
        f_idx = vocab.get(term)
        if f_idx is None or f_idx not in active_tfidf:
            continue
        contrib = active_tfidf[f_idx] * float(coef[f_idx])
        per_occ = contrib / len(positions)
        for pos in positions:
            token_scores[pos] += per_occ

    for bigram, pairs in bi_positions.items():
        f_idx = vocab.get(bigram)
        if f_idx is None or f_idx not in active_tfidf:
            continue
        contrib = active_tfidf[f_idx] * float(coef[f_idx])
        per_half = (0.5 * contrib) / len(pairs)
        for p1, p2 in pairs:
            token_scores[p1] += per_half
            token_scores[p2] += per_half

    # Map cleaned-text token spans back to exact raw intervals via CleanResult.span_map
    raw_weights: dict[tuple[int, int], float] = defaultdict(float)
    span_map = clean_res.span_map
    n_map = len(span_map)
    for (_, c_start, c_end), score in zip(tok_spans, token_scores):
        if abs(score) <= 1e-12:
            continue
        if c_start < 0 or c_end <= c_start or c_end > n_map:
            continue
        orig_start = span_map[c_start][0]
        orig_end = span_map[c_end - 1][1]
        if 0 <= orig_start < orig_end <= len(raw_text):
            raw_weights[(orig_start, orig_end)] += float(score)

    return _dedup_non_overlapping_highlights(raw_text, raw_weights, label=label, top_k=top_k)


def render_highlighted_html(raw_text: str, highlights: list[dict[str, Any]]) -> str:
    """Render XSS-safe HTML with red (positive) and blue (negative) highlight spans."""
    if not raw_text:
        return ""
    if not highlights:
        return f"<div class='mal-highlight-box'>{html.escape(raw_text)}</div>"

    valid = sorted(
        [h for h in highlights if 0 <= int(h["start"]) < int(h["end"]) <= len(raw_text)],
        key=lambda x: int(x["start"]),
    )
    max_abs = max((abs(float(h["weight"])) for h in valid), default=1.0)
    if max_abs <= 1e-12:
        max_abs = 1.0

    parts: list[str] = ["<div class='mal-highlight-box' style='line-height:1.8;white-space:pre-wrap;'>"]
    cursor = 0
    for h in valid:
        s = int(h["start"])
        e = int(h["end"])
        if s < cursor:
            continue
        if s > cursor:
            parts.append(html.escape(raw_text[cursor:s]))
        w = float(h["weight"])
        alpha = min(0.75, max(0.12, 0.72 * abs(w) / max_abs))
        bg = f"rgba(228, 87, 86, {alpha:.2f})" if w >= 0 else f"rgba(76, 120, 168, {alpha:.2f})"
        title_attr = html.escape(f"{h.get('label', '')}: {w:+.4f}", quote=True)
        piece = html.escape(raw_text[s:e])
        parts.append(
            f"<mark title=\"{title_attr}\" style=\"background:{bg};padding:1px 3px;border-radius:3px;\">"
            f"{piece}</mark>"
        )
        cursor = e
    if cursor < len(raw_text):
        parts.append(html.escape(raw_text[cursor:]))
    parts.append("</div>")
    return "".join(parts)
