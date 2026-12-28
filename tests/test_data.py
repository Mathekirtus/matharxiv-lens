"""Data pipeline unit tests (G0 fast) and frozen dataset integrity tests (G1 data)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from mal.config import load_yaml, resolve_project_path
from mal.data.clean import clean_text
from mal.data.filter import parse_versions_dates, strip_arxiv_version
from mal.data.labels import freeze_target_labels_from_train, parse_categories
from mal.data.tokenize import tokenize
from mal.utils import sha1_of


# --- G0 Fast Unit Tests (no dataset required) ---


def test_alias_and_primary_parsing() -> None:
    aliases = {"cs.NA": "math.NA", "stat.TH": "math.ST"}
    excluded = {"math.MP", "math.IT", "math.GM", "math.HO"}
    target = {"math.NA", "math.AP", "math.ST"}

    primary, labels, others = parse_categories("cs.NA math.AP math-ph", aliases, excluded, target)
    assert primary == "math.NA"
    assert labels == ["math.NA", "math.AP"]
    assert others == ["math-ph"]

    # Deduplication after alias merge
    p2, l2, _ = parse_categories("stat.TH math.ST math.AP", aliases, excluded, target)
    assert p2 == "math.ST"
    assert l2 == ["math.ST", "math.AP"]


def test_train_only_label_freezing_deterministic() -> None:
    cfg = load_yaml("configs/data.yaml")
    # Make math.GR fall below threshold (1500) so math.GT / math.RT replaces deterministically
    train_primaries: list[str] = []
    for item in cfg["candidate_labels"]:
        count = 2000 if item["code"] != "math.GR" else 500
        train_primaries.extend([item["code"]] * count)
    # Tie between math.RT and math.GT at 1800 -> lexicographic tie-break picks math.GT
    train_primaries.extend(["math.RT"] * 1800)
    train_primaries.extend(["math.GT"] * 1800)

    frozen = freeze_target_labels_from_train(train_primaries, cfg)
    assert "math.GR" not in frozen["labels"]
    assert "math.GT" in frozen["labels"]
    assert len(frozen["labels"]) == 12
    assert frozen["labels"] == sorted(frozen["labels"])


def test_versions_date_parsing_and_id_strip() -> None:
    versions = [
        {"version": "v1", "created": "Mon, 4 Jan 2021 12:00:00 GMT"},
        {"version": "v2", "created": "Tue, 19 Feb 2024 09:30:00 GMT"},
    ]
    first_dt, last_dt, v_cnt = parse_versions_dates(versions)
    assert first_dt == date(2021, 1, 4)
    assert last_dt == date(2024, 2, 19)
    assert v_cnt == 2
    assert strip_arxiv_version("2301.01234v3") == "2301.01234"


def test_msc_stripping_positive_and_negative() -> None:
    # Positive: explicit MSC clause and trailing MSC code list
    raw1 = "We prove global existence for wave equations. MSC 2020: 35L05, 35B40."
    r1 = clean_text(raw1, "keep")
    assert r1.msc_stripped is True
    assert "35L05" not in r1.text
    assert "wave equations" in r1.text

    raw2 = "We study modular forms on Shimura varieties. (11F70, 11G18)"
    r2 = clean_text(raw2, "keep")
    assert r2.msc_stripped is True
    assert "11F70" not in r2.text

    # Negative: Theorem 35 and R^3 must NOT be stripped
    raw3 = "In Theorem 35 we classify smooth surfaces in $R^3$ with constant curvature."
    r3 = clean_text(raw3, "keep")
    assert r3.msc_stripped is False
    assert "Theorem 35" in r3.text
    assert "$R^3$" in r3.text


def test_latex_stripping_edge_cases() -> None:
    # Escaped \$ is not a delimiter; inline, display, \(...\), \[...\] are stripped
    raw = r"Cost is \$5 while $\Delta u = f$ and $$\int_0^1 x^2 dx$$ with \(a+b\) and \[c+d\]."
    res = clean_text(raw, "strip")
    assert res.has_latex is True
    assert res.latex_count == 4
    assert r"\$5" in res.text
    assert "[MATH]" in res.text
    assert r"\Delta" not in res.text
    assert res.unmatched_dollar is False

    # Unmatched $ kept intact and reported
    raw_unmatched = "We consider $x + y and then stop."
    res_u = clean_text(raw_unmatched, "strip")
    assert res_u.unmatched_dollar is True
    assert "$x + y" in res_u.text

    # Adjacent math environments merge into single [MATH]
    raw_adj = "Let $a$ $b$ be integers."
    res_adj = clean_text(raw_adj, "strip")
    assert res_adj.text == "Let [MATH] be integers."


def test_math_token_case_preserved() -> None:
    # P1-01 regression assertion
    assert tokenize("We prove [MATH] bounds") == ["we", "prove", "[MATH]", "bounds"]
    assert tokenize(r"We prove [MATH] bounds for \Delta and \delta in L^p vs l^p") == [
        "we",
        "prove",
        "[MATH]",
        "bounds",
        "for",
        r"\Delta",
        "and",
        r"\delta",
        "in",
        "L",
        "^",
        "p",
        "vs",
        "l",
        "^",
        "p",
    ]


def test_clean_span_map_roundtrip() -> None:
    # P1-05 regression assertion
    raw = r"We study $\mathcal{O}_X$-modules on smooth varieties."
    res = clean_text(raw, "strip")
    assert len(res.span_map) == len(res.text)
    idx = res.text.index("[MATH]")
    s, e = res.span_map[idx]
    assert raw[s:e] == r"$\mathcal{O}_X$"
    # Every character of [MATH] maps to the full original formula span
    for k in range(idx, idx + len("[MATH]")):
        assert res.span_map[k] == (s, e)
    # Ordinary words map accurately too
    w_idx = res.text.index("varieties")
    ws = res.span_map[w_idx][0]
    we = res.span_map[w_idx + len("varieties") - 1][1]
    assert raw[ws:we] == "varieties"


def test_clean_span_map_with_html_and_msc() -> None:
    raw = "A &amp; B prove $x &lt; y$ in space.\n\nMSC: 35J60.  Final   claim."
    res = clean_text(raw, "strip")
    assert len(res.span_map) == len(res.text)
    assert res.msc_stripped is True
    for s, e in res.span_map:
        assert 0 <= s < e <= len(raw)
    idx = res.text.index("[MATH]")
    s, e = res.span_map[idx]
    assert raw[s:e] == "$x &lt; y$"


# --- G1 Data Integrity Tests (require papers_v1.parquet) ---


@pytest.mark.data
def test_temporal_boundaries(df) -> None:
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    assert len(tr) > 0 and len(va) > 0 and len(te) > 0
    assert tr.first_date.max() < va.first_date.min() <= va.first_date.max() < te.first_date.min()


@pytest.mark.data
def test_unique_ids_and_texts(df) -> None:
    assert df.arxiv_id.is_unique
    assert df.text_sha1.is_unique


@pytest.mark.data
def test_labels_valid(df, label_cfg) -> None:
    targets = set(label_cfg["labels"])
    assert 10 <= len(targets) <= 12
    assert df.labels.map(lambda ls: len(ls) > 0 and set(ls) <= targets).all()
    assert df.apply(lambda r: r.primary in r.labels, axis=1).all()


@pytest.mark.data
def test_split_file_frozen(parquet_path: Path) -> None:
    sha_file = resolve_project_path("data/processed/SPLITS_SHA1.txt")
    assert sha_file.exists()
    assert sha1_of(parquet_path) == sha_file.read_text(encoding="utf-8").strip()


@pytest.mark.data
def test_cross_boundary_revision_logged(df, split_stats: dict) -> None:
    assert "cross_boundary_revision" in df.columns
    assert "last_version_date" in df.columns
    assert "version_count" in df.columns
    assert "cross_boundary_ratio" in split_stats
    raw_meta = resolve_project_path("data/processed/raw_snapshot_meta.json")
    assert raw_meta.exists()
