"""Case-aware tokenizer preserving [MATH], LaTeX macros, and single-letter math symbols (P1-01)."""

from __future__ import annotations

import re

# Priority-ordered token specification:
# 1) Exact [MATH] placeholder (preserved uppercase)
# 2) LaTeX commands like \Delta, \delta, \mathcal (case preserved)
# 3) Alphabetic words (including hyphenated words like Navier-Stokes, semi-Riemannian)
#    - length >= 2: lowercased (standard English word normalization)
#    - length == 1: case preserved (distinguishes L^p vs l^p, G vs g)
# 4) Numbers (integers or decimals)
# 5) Explicit math structure symbols ^ and _
_TOKEN_RE = re.compile(
    r"(\[MATH\])|"
    r"(\\[A-Za-z]+)|"
    r"([A-Za-z]+(?:-[A-Za-z]+)*)|"
    r"(\d+(?:\.\d+)?)|"
    r"([\^_])"
)


def tokenize_with_spans(text: str) -> list[tuple[str, int, int]]:
    """Tokenize text preserving [MATH] and \\LaTeXMacro case, returning (token, start, end)."""
    results: list[tuple[str, int, int]] = []
    for m in _TOKEN_RE.finditer(text):
        start, end = m.span()
        if m.group(1) is not None:
            results.append((m.group(1), start, end))
        elif m.group(2) is not None:
            results.append((m.group(2), start, end))
        elif m.group(3) is not None:
            word = m.group(3)
            # Lowercase multi-letter English words; keep single-letter variables case-sensitive
            tok = word.lower() if len(word) >= 2 else word
            results.append((tok, start, end))
        elif m.group(4) is not None:
            results.append((m.group(4), start, end))
        elif m.group(5) is not None:
            results.append((m.group(5), start, end))
    return results


def tokenize(text: str) -> list[str]:
    """Case-aware tokenizer for TF-IDF (lowercase=False), Word2Vec, and TextCNN."""
    return [tok for tok, _, _ in tokenize_with_spans(text)]
