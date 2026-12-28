"""Inference API, decision monotonicity (P0-03), 3-layer cache (P1-07/08), and validation tests."""

from __future__ import annotations

import urllib.error
from unittest.mock import patch

import numpy as np
import pytest

from mal.data.clean import CleanResult, clean_text
from mal.explain.linear import explain_linear, render_highlighted_html
from mal.inference.api import InferenceCache, analyze, decide
from mal.inference.arxiv_api import ArxivFetchError, fetch_arxiv
from mal.inference.validate import InvalidInputError, parse_arxiv_id, validate_text_input


class _CountingDummyClassifier:
    """Deterministic lightweight classifier for G0 fast inference & cache tests."""

    def __init__(self, run_id: str = "dummy_v1", variant: str = "keep") -> None:
        self.labels = ["math.AG", "math.AP", "math.PR"]
        self.text_variant = variant
        self.meta = {
            "run_id": run_id,
            "model_type": "dummy",
            "text_variant": variant,
            "max_len": 128,
            "thresholds": {"math.AG": 0.50, "math.AP": 0.45, "math.PR": 0.55},
        }
        self.predict_calls = 0

    def clean(self, text: str) -> CleanResult:
        return clean_text(text, self.text_variant)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        self.predict_calls += 1
        out = []
        for t in texts:
            # Make scores sensitive to exact casing ($L^p$ vs $l^p$) to test case-preserving cache key!
            if "L^p" in t:
                out.append([0.20, 0.72, 0.48])
            elif "l^p" in t:
                out.append([0.65, 0.25, 0.30])
            else:
                out.append([0.30, 0.40, 0.35])
        return np.asarray(out, dtype=np.float32)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 4), dtype=np.float32) * 0.5


class _CountingDummyIndex:
    def __init__(self, index_id: str = "idx_dummy") -> None:
        self.index_id = index_id
        self.query_calls = 0

    def query_text(self, text: str, top_k: int = 5, exclude_arxiv_id: str | None = None) -> list[dict]:
        self.query_calls += 1
        items = [
            {"arxiv_id": "2101.00001", "title": "Paper A", "year": 2021, "labels": ["math.AP"], "score": 0.92, "url": "https://arxiv.org/abs/2101.00001", "split": "train"},
            {"arxiv_id": "2202.00002", "title": "Paper B", "year": 2022, "labels": ["math.PR"], "score": 0.81, "url": "https://arxiv.org/abs/2202.00002", "split": "train"},
            {"arxiv_id": "2303.00003", "title": "Paper C", "year": 2023, "labels": ["math.AG"], "score": 0.73, "url": "https://arxiv.org/abs/2303.00003", "split": "val"},
        ]
        if exclude_arxiv_id:
            items = [x for x in items if x["arxiv_id"] != exclude_arxiv_id]
        return items[:top_k]


def test_decide_monotonicity_p0_03_counterexample() -> None:
    """P0-03 counterexample: predicted MUST shrink monotonically as delta increases, allowing empty."""
    scores = {"math.AG": 0.42, "math.AP": 0.58, "math.PR": 0.31}
    thresholds = {"math.AG": 0.40, "math.AP": 0.50, "math.PR": 0.50}

    deltas = [-0.20, -0.10, 0.0, 0.05, 0.10, 0.20]
    prev_set: set[str] | None = None
    for d in deltas:
        pred, top1, below, thr_used = decide(scores, thresholds, delta=d)
        assert top1 == "math.AP"  # top1_fallback never changes with delta
        assert all(0.05 <= v <= 0.95 for v in thr_used.values())
        cur_set = set(pred)
        if prev_set is not None:
            assert cur_set <= prev_set, f"Monotonicity violated at delta={d}: {cur_set} not <= {prev_set}"
        assert below == (len(pred) == 0)
        prev_set = cur_set

    # At delta=+0.20, thresholds are [0.60, 0.70, 0.70] -> predicted MUST be empty (not forced top-1!)
    pred_hi, top1_hi, below_hi, _ = decide(scores, thresholds, delta=0.20)
    assert pred_hi == []
    assert below_hi is True
    assert top1_hi == "math.AP"


def test_validate_empty_and_warnings() -> None:
    with pytest.raises(InvalidInputError):
        validate_text_input("")
    with pytest.raises(InvalidInputError):
        validate_text_input("   \n\t  ")

    _, warns_short, _ = validate_text_input("Short math text.")
    assert any("较短" in w for w in warns_short)

    _, warns_zh, _ = validate_text_input("这是一段纯中文数学摘要，用来验证非英文提示信息是否触发。")
    assert any("非英文" in w for w in warns_zh)


def test_parse_arxiv_id_valid_and_invalid() -> None:
    assert parse_arxiv_id("2401.12345v2") == "2401.12345"
    assert parse_arxiv_id("https://arxiv.org/abs/2305.01234v1") == "2305.01234"
    assert parse_arxiv_id("https://arxiv.org/pdf/2305.01234.pdf") == "2305.01234"
    assert parse_arxiv_id("math/0601001v3") == "math/0601001"
    assert parse_arxiv_id("math.AP/0501234") == "math.AP/0501234"
    assert parse_arxiv_id("arXiv:2401.00012") == "2401.00012"

    for bad in ("", "not-an-id", "12345", "https://example.com/2401.12345"):
        with pytest.raises(InvalidInputError):
            parse_arxiv_id(bad)


def test_arxiv_fetch_timeout_fallback() -> None:
    with patch("mal.inference.arxiv_api.lookup_local_paper", return_value=None):
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("timed out")):
            with pytest.raises(ArxivFetchError):
                fetch_arxiv("2501.99999", min_interval_sec=0.0)


def test_analyze_mvp_contract_and_three_layer_cache_p1_07_08() -> None:
    clf = _CountingDummyClassifier()
    idx = _CountingDummyIndex()
    cache = InferenceCache()

    txt_upper = "We establish global regularity bounds in $L^p$ spaces for elliptic partial differential equations with rough coefficients on bounded domains."
    txt_lower = "We establish global regularity bounds in $l^p$ spaces for elliptic partial differential equations with rough coefficients on bounded domains."

    res1 = analyze(text=txt_upper, clf=clf, index=idx, threshold_delta=0.0, top_k_similar=2, cache=cache)
    expected_keys = {
        "model",
        "input",
        "scores",
        "score_margins",
        "top1_fallback",
        "top3",
        "predicted",
        "below_threshold",
        "thresholds_used",
        "highlights",
        "similar",
        "known_paper",
        "latency_ms",
        "warnings",
    }
    assert expected_keys <= set(res1.keys())
    assert clf.predict_calls == 1
    assert idx.query_calls == 1
    assert len(res1["similar"]) == 2
    assert res1["similar"][0]["score"] >= res1["similar"][1]["score"]

    # Delta change -> ZERO re-classification and ZERO re-retrieval!
    res_delta = analyze(text=txt_upper, clf=clf, index=idx, threshold_delta=0.2, top_k_similar=2, cache=cache)
    assert clf.predict_calls == 1
    assert idx.query_calls == 1
    assert set(res_delta["predicted"]) <= set(res1["predicted"])

    # Changing top_k_similar -> hits classify cache, recomputes retrieval only (Layer-3 independent!)
    res_k3 = analyze(text=txt_upper, clf=clf, index=idx, threshold_delta=0.0, top_k_similar=3, cache=cache)
    assert clf.predict_calls == 1
    assert idx.query_calls == 2
    assert len(res_k3["similar"]) == 3

    # Case-preserving raw_text_sha1 (P1-08): $l^p$ MUST NOT collide with $L^p$!
    res_lower = analyze(text=txt_lower, clf=clf, index=idx, threshold_delta=0.0, top_k_similar=2, cache=cache)
    assert clf.predict_calls == 2
    assert res_lower["input"]["raw_text_sha1"] != res1["input"]["raw_text_sha1"]
    assert res_lower["top1_fallback"] == "math.AG"
    assert res1["top1_fallback"] == "math.AP"


def test_render_highlighted_html_xss_escaped() -> None:
    raw = "We prove <script>alert(1)</script> bounds for $\\Delta u = f$."
    s1 = raw.index("<script>")
    e1 = s1 + len("<script>alert(1)</script>")
    s2 = raw.index(r"$\Delta u = f$")
    e2 = s2 + len(r"$\Delta u = f$")
    highlights = [
        {"start": s1, "end": e1, "token": raw[s1:e1], "weight": 0.42, "label": "math.AP"},
        {"start": s2, "end": e2, "token": raw[s2:e2], "weight": -0.25, "label": "math.AP"},
    ]
    rendered = render_highlighted_html(raw, highlights)
    assert "<script>" not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "$\\Delta u = f$" in rendered


def test_linear_explain_strip_span_map_exact() -> None:
    from mal.models.tfidf_lr import TfidfLrClassifier

    texts = [
        "We prove Sobolev regularity for $\\Delta u = f$ on smooth bounded domains in analysis.",
        "We study elliptic partial differential equations with $\\nabla u$ bounds and energy estimates.",
        "We classify algebraic varieties and coherent $\\mathcal{O}_X$-modules on projective schemes.",
        "We compute cohomology of vector bundles on smooth algebraic varieties and moduli spaces.",
        "We establish central limit theorems for Markov chains and stochastic processes on graphs.",
        "We prove concentration inequalities for random matrices and branching random walks.",
    ]
    y = np.asarray(
        [
            [0, 1, 0],
            [0, 1, 0],
            [1, 0, 0],
            [1, 0, 0],
            [0, 0, 1],
            [0, 0, 1],
        ],
        dtype=np.int32,
    )
    clf = TfidfLrClassifier(
        labels=["math.AG", "math.AP", "math.PR"],
        text_variant="strip",
        vectorizer_kwargs={"min_df": 1, "ngram_range": (1, 2)},
        classifier_kwargs={"C": 2.0},
    ).fit(texts, y)
    raw = "We study coherent $\\mathcal{O}_X$-modules on smooth algebraic varieties."
    hl = explain_linear(clf, raw, label_idx=0, top_k=20)
    assert len(hl) > 0
    for h in hl:
        assert 0 <= h["start"] < h["end"] <= len(raw)
        assert raw[h["start"] : h["end"]] == h["token"]
    # Verify non-overlapping sorted order
    for a, b in zip(hl, hl[1:]):
        assert a["end"] <= b["start"]
    # If [MATH] contributed, it MUST map back to the full raw formula $\mathcal{O}_X$
    math_hl = [h for h in hl if r"\mathcal{O}_X" in h["token"]]
    if math_hl:
        assert math_hl[0]["token"] == r"$\mathcal{O}_X$"


def test_analyze_empty_raises_invalid_input() -> None:
    clf = _CountingDummyClassifier()
    with pytest.raises(InvalidInputError):
        analyze(text="   ", clf=clf)
