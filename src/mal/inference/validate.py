"""Input validation and arXiv ID parsing for inference API (§5.3, §5.6)."""

from __future__ import annotations

import re


class InvalidInputError(ValueError):
    """Raised when user input (text or arXiv ID) cannot be analyzed."""


_NEW_ARXIV_RE = re.compile(r"^\d{4}\.\d{4,5}(?:v\d+)?$")
_OLD_ARXIV_RE = re.compile(r"^[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?$")
_ARXIV_URL_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?arxiv\.org/(?:abs|pdf)/([^\s?#]+?)(?:\.pdf)?/?$",
    re.IGNORECASE,
)
_EN_WORD_RE = re.compile(r"[A-Za-z]{2,}")


def parse_arxiv_id(raw: str) -> str:
    """Validate and normalize an arXiv identifier or URL, stripping version suffix."""
    s = (raw or "").strip()
    if not s:
        raise InvalidInputError("请输入 arXiv 编号或链接，例如 2401.12345 或 https://arxiv.org/abs/2401.12345")

    m = _ARXIV_URL_RE.match(s)
    if m:
        s = m.group(1).strip()

    if s.lower().startswith("arxiv:"):
        s = s[6:].strip()

    if _NEW_ARXIV_RE.match(s) or _OLD_ARXIV_RE.match(s):
        return re.sub(r"v\d+$", "", s)

    raise InvalidInputError(
        f"无法识别的 arXiv 编号格式：{raw!r}。示例：2401.12345、math/0601001 或 https://arxiv.org/abs/2401.12345"
    )


def validate_text_input(text: str | None) -> tuple[str, list[str], int]:
    """Validate pasted title/abstract text, returning (text, warnings, n_words).

    Raises InvalidInputError if text is empty or whitespace-only.
    """
    if text is None or not str(text).strip():
        raise InvalidInputError("请输入论文标题和摘要，或选择内置演示样例。")

    raw = str(text).strip()
    warnings: list[str] = []

    en_words = _EN_WORD_RE.findall(raw)
    n_words = len(raw.split())
    if len(en_words) < 20:
        warnings.append(f"输入较短（仅检测到 {len(en_words)} 个英文词，建议 ≥ 20 词），预测稳定性可能下降。")

    # ASCII letter ratio check (ignoring whitespace, digits, and punctuation/math symbols)
    letters = [ch for ch in raw if ch.isalpha()]
    if letters:
        ascii_letters = sum(1 for ch in letters if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
        ratio = ascii_letters / len(letters)
        if ratio < 0.70:
            warnings.append("检测到较多非英文字符：本系统模型仅基于英文 arXiv 数学摘要训练，结果仅供参考。")

    return raw, warnings, n_words


def split_title_abstract(raw_text: str) -> tuple[str, str]:
    """Split user pasted text into (title, abstract) if multi-line; else ('', raw_text)."""
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if len(lines) >= 2 and len(lines[0]) <= 300:
        return lines[0], "\n".join(lines[1:])
    return "", raw_text
