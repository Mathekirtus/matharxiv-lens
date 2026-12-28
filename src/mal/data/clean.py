"""Text cleaning with exact character span mapping back to raw text (P1-05) and LaTeX keep/strip."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class CleanResult:
    """Cleaned text plus exact mapping from every output char to raw text interval [s, e)."""

    text: str
    span_map: list[tuple[int, int]]
    has_latex: bool
    latex_count: int
    msc_stripped: bool
    unmatched_dollar: bool = False


# HTML entity pattern so we can unescape while preserving exact raw character spans
_HTML_ENTITY_RE = re.compile(r"&(?:#\d+|#x[0-9A-Fa-f]+|[A-Za-z][A-Za-z0-9]+);")

# MSC leakage patterns:
# 1) Explicit MSC / AMS subject classification clause
_MSC_CLAUSE_RE = re.compile(
    r"(?i)\b(?:MSC(?:\s*\(\d{4}\)|\s*\d{4})?|Mathematics\s+Subject\s+Classification(?:\s*\(\d{4}\))?|"
    r"AMS\s+(?:20\d{2}\s+)?subject\s+classif(?:ication)?s?)"
    r"\s*[:\-–—]?\s*[^.\n]*\.?"
)

# 2) Trailing/bracketed MSC code list (e.g., "35J60, 35B45" or "Primary 11F70; Secondary 11G05")
# Careful NOT to match "Theorem 35", "R^3", or ordinary prose numbers: MSC codes are strictly 2 digits + 1 UPPER letter + 2 digits (or xx/XX)
_MSC_CODE = r"\b\d{2}[A-Z](?:\d{2}|xx|XX)\b"
_MSC_TRAILING_RE = re.compile(
    rf"(?i)(?:[\(\[]\s*)?"
    rf"(?:(?:primary|secondary)\s*[:\-]?\s*)?"
    rf"{_MSC_CODE}(?:\s*[,;/&\s]\s*(?:(?:primary|secondary)\s*[:\-]?\s*)?{_MSC_CODE})+"
    rf"(?:\s*[\)\]])?\.?\s*$"
)
_MSC_PRIMARY_SECONDARY_RE = re.compile(
    rf"(?i)\b(?:primary|secondary)\s*[:\-]?\s*{_MSC_CODE}"
    rf"(?:\s*[,;/]\s*(?:(?:primary|secondary)\s*[:\-]?\s*)?{_MSC_CODE})*\.?"
)
_MSC_PAREN_SINGLE_RE = re.compile(rf"[\(\[]\s*{_MSC_CODE}\s*[\)\]]\s*\.?\s*$")

# Residual LaTeX macros outside math delimiters, e.g., \mathcal{O}, \mathbb{R}, \operatorname{Spec}
_RESIDUAL_LATEX_RE = re.compile(
    r"\\[A-Za-z]+(?:\s*(?:\[[^\]]*\]|\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}))*"
)


def _unescape_with_spans(raw: str) -> tuple[str, list[tuple[int, int]]]:
    """Unescape HTML entities while preserving exact raw character span for every char."""
    out_chars: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0
    n = len(raw)
    for m in _HTML_ENTITY_RE.finditer(raw):
        start, end = m.span()
        if start > pos:
            for i in range(pos, start):
                out_chars.append(raw[i])
                spans.append((i, i + 1))
        decoded = html.unescape(m.group(0))
        for ch in decoded:
            out_chars.append(ch)
            spans.append((start, end))
        pos = end
    if pos < n:
        for i in range(pos, n):
            out_chars.append(raw[i])
            spans.append((i, i + 1))
    return "".join(out_chars), spans


def _normalize_whitespace_with_spans(
    text: str, spans: list[tuple[int, int]]
) -> tuple[str, list[tuple[int, int]]]:
    """Collapse runs of whitespace/newlines to a single space and strip leading/trailing space."""
    out_chars: list[str] = []
    out_spans: list[tuple[int, int]] = []
    i = 0
    n = len(text)
    while i < n and text[i].isspace():
        i += 1
    while i < n:
        if text[i].isspace():
            ws_start = spans[i][0]
            ws_end = spans[i][1]
            i += 1
            while i < n and text[i].isspace():
                ws_end = max(ws_end, spans[i][1])
                i += 1
            if i < n:  # don't append trailing space
                out_chars.append(" ")
                out_spans.append((ws_start, ws_end))
        else:
            out_chars.append(text[i])
            out_spans.append(spans[i])
            i += 1
    return "".join(out_chars), out_spans


def _delete_intervals(
    text: str, spans: list[tuple[int, int]], intervals: list[tuple[int, int]]
) -> tuple[str, list[tuple[int, int]]]:
    """Delete character intervals [s, e) from (text, spans) and re-normalize spaces."""
    if not intervals:
        return text, spans
    merged: list[tuple[int, int]] = []
    for s, e in sorted(intervals):
        if s >= e:
            continue
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    out_chars: list[str] = []
    out_spans: list[tuple[int, int]] = []
    cur = 0
    for s, e in merged:
        if cur < s:
            out_chars.extend(text[cur:s])
            out_spans.extend(spans[cur:s])
        cur = max(cur, e)
    if cur < len(text):
        out_chars.extend(text[cur:])
        out_spans.extend(spans[cur:])
    return _normalize_whitespace_with_spans("".join(out_chars), out_spans)


def _strip_msc_with_spans(
    text: str, spans: list[tuple[int, int]]
) -> tuple[str, list[tuple[int, int]], bool]:
    """Remove MSC classification clauses/codes while maintaining exact raw span_map."""
    intervals: list[tuple[int, int]] = []
    for pat in (_MSC_CLAUSE_RE, _MSC_PRIMARY_SECONDARY_RE):
        for m in pat.finditer(text):
            intervals.append(m.span())
    stripped = bool(intervals)
    if intervals:
        text, spans = _delete_intervals(text, spans, intervals)

    # Check trailing MSC code lists after explicit clause removal
    trailing_intervals: list[tuple[int, int]] = []
    for pat in (_MSC_TRAILING_RE, _MSC_PAREN_SINGLE_RE):
        m = pat.search(text)
        if m:
            trailing_intervals.append(m.span())
    if trailing_intervals:
        stripped = True
        text, spans = _delete_intervals(text, spans, trailing_intervals)

    return text, spans, stripped


def _is_escaped(text: str, idx: int) -> bool:
    """Return True if character at idx is preceded by an odd number of backslashes."""
    bs = 0
    j = idx - 1
    while j >= 0 and text[j] == "\\":
        bs += 1
        j -= 1
    return (bs % 2) == 1


def _find_math_spans(text: str) -> tuple[list[tuple[int, int]], bool]:
    """Scan text left-to-right for LaTeX math environments: $$...$$, $...$, \\(...\\), \\[...\\].

    - Escaped `\\$` is NOT treated as a delimiter.
    - Unmatched `$` is left intact and flagged via `unmatched_dollar=True`.
    Returns (list of non-overlapping [start, end) spans, unmatched_dollar).
    """
    n = len(text)
    i = 0
    found: list[tuple[int, int]] = []
    unmatched_dollar = False

    while i < n:
        # 1) Display math $$ ... $$
        if text[i] == "$" and i + 1 < n and text[i + 1] == "$" and not _is_escaped(text, i):
            j = i + 2
            close_pos = -1
            while j + 1 < n:
                if text[j] == "$" and text[j + 1] == "$" and not _is_escaped(text, j):
                    close_pos = j + 2
                    break
                j += 1
            if close_pos != -1:
                found.append((i, close_pos))
                i = close_pos
                continue
            unmatched_dollar = True
            i += 2
            continue

        # 2) Inline math $ ... $
        if text[i] == "$" and not _is_escaped(text, i):
            j = i + 1
            close_pos = -1
            while j < n:
                if text[j] == "$" and not _is_escaped(text, j):
                    # Avoid closing single-$ on a $$ delimiter unless needed
                    if j + 1 < n and text[j + 1] == "$":
                        j += 2
                        continue
                    close_pos = j + 1
                    break
                j += 1
            if close_pos != -1 and close_pos > i + 1:
                found.append((i, close_pos))
                i = close_pos
                continue
            unmatched_dollar = True
            i += 1
            continue

        # 3) \( ... \)
        if text[i] == "\\" and i + 1 < n and text[i + 1] == "(" and not _is_escaped(text, i):
            j = i + 2
            close_pos = -1
            while j + 1 < n:
                if text[j] == "\\" and text[j + 1] == ")" and not _is_escaped(text, j):
                    close_pos = j + 2
                    break
                j += 1
            if close_pos != -1:
                found.append((i, close_pos))
                i = close_pos
                continue
            i += 2
            continue

        # 4) \[ ... \]
        if text[i] == "\\" and i + 1 < n and text[i + 1] == "[" and not _is_escaped(text, i):
            j = i + 2
            close_pos = -1
            while j + 1 < n:
                if text[j] == "\\" and text[j + 1] == "]" and not _is_escaped(text, j):
                    close_pos = j + 2
                    break
                j += 1
            if close_pos != -1:
                found.append((i, close_pos))
                i = close_pos
                continue
            i += 2
            continue

        i += 1

    return found, unmatched_dollar


def _merge_math_and_residual_spans(
    text: str, math_spans: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Combine explicit math environment spans with outside residual \\macro{...} spans."""
    # Mark indices covered by explicit math spans
    occupied = [False] * len(text)
    for s, e in math_spans:
        for idx in range(s, e):
            occupied[idx] = True

    combined = list(math_spans)
    for m in _RESIDUAL_LATEX_RE.finditer(text):
        s, e = m.span()
        # Skip escaped punctuation/delimiters or already-covered spans
        if any(occupied[idx] for idx in range(s, e)):
            continue
        # Avoid replacing common text escapes like \n or escaped \$ (regex only matches \[A-Za-z]+)
        combined.append((s, e))

    combined.sort()
    return combined


def clean_text(raw: str, variant: str = "keep") -> CleanResult:
    """Clean raw text for 'keep' or 'strip' variant and return CleanResult with span_map.

    In 'strip' mode, every character of the inserted '[MATH]' token maps to the full
    original formula interval (orig_start, orig_end) in `raw` (P1-05).
    """
    if variant not in ("keep", "strip"):
        raise ValueError(f"Unsupported text_variant: {variant!r}; expected 'keep' or 'strip'.")

    if not raw:
        return CleanResult(
            text="",
            span_map=[],
            has_latex=False,
            latex_count=0,
            msc_stripped=False,
            unmatched_dollar=False,
        )

    # Step 1: HTML entity unescape + whitespace normalization
    text, spans = _unescape_with_spans(raw)
    text, spans = _normalize_whitespace_with_spans(text, spans)

    # Step 2: MSC leakage stripping
    text, spans, msc_stripped = _strip_msc_with_spans(text, spans)

    # Detect math spans on normalized text (used for both metadata & strip replacement)
    math_spans, unmatched_dollar = _find_math_spans(text)
    latex_count = len(math_spans)
    has_latex = latex_count > 0

    if variant == "keep":
        return CleanResult(
            text=text,
            span_map=spans,
            has_latex=has_latex,
            latex_count=latex_count,
            msc_stripped=msc_stripped,
            unmatched_dollar=unmatched_dollar,
        )

    # Step 3 (strip variant): replace math spans + residual \macro{...} with [MATH]
    replace_spans = _merge_math_and_residual_spans(text, math_spans)
    if not replace_spans:
        return CleanResult(
            text=text,
            span_map=spans,
            has_latex=has_latex,
            latex_count=latex_count,
            msc_stripped=msc_stripped,
            unmatched_dollar=unmatched_dollar,
        )

    # Merge adjacent replace spans separated only by whitespace so adjacent [MATH] collapse cleanly
    merged_groups: list[tuple[int, int]] = []
    for s, e in replace_spans:
        if merged_groups:
            prev_s, prev_e = merged_groups[-1]
            between = text[prev_e:s]
            if between == "" or between.isspace():
                merged_groups[-1] = (prev_s, max(prev_e, e))
                continue
        merged_groups.append((s, e))

    out_chars: list[str] = []
    out_spans: list[tuple[int, int]] = []
    token = "[MATH]"
    cur = 0
    for s, e in merged_groups:
        if cur < s:
            out_chars.extend(text[cur:s])
            out_spans.extend(spans[cur:s])
        # Compute full original span covering [s, e)
        orig_start = spans[s][0]
        orig_end = spans[e - 1][1]
        for ch in token:
            out_chars.append(ch)
            out_spans.append((orig_start, orig_end))
        cur = e
    if cur < len(text):
        out_chars.extend(text[cur:])
        out_spans.extend(spans[cur:])

    # Final whitespace normalization (preserves [MATH] span_map intact)
    final_text, final_spans = _normalize_whitespace_with_spans("".join(out_chars), out_spans)
    assert len(final_text) == len(final_spans)
    return CleanResult(
        text=final_text,
        span_map=final_spans,
        has_latex=has_latex,
        latex_count=latex_count,
        msc_stripped=msc_stripped,
        unmatched_dollar=unmatched_dollar,
    )


def combine_title_abstract(title: str, abstract: str) -> str:
    """Combine title and abstract consistently for modeling."""
    t = (title or "").strip()
    a = (abstract or "").strip()
    if t and a:
        return f"{t}\n{a}"
    return t or a
