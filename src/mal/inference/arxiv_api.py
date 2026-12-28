"""arXiv paper lookup: local frozen dataset first, then official export.arxiv.org API (§5.3)."""

from __future__ import annotations

import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pandas as pd

from mal.config import resolve_project_path
from mal.inference.validate import parse_arxiv_id

_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
_RATE_LOCK = threading.Lock()
_LAST_REQUEST_TS = 0.0
_LOCAL_LOOKUP_CACHE: dict[str, dict[str, dict[str, Any]]] = {}


class ArxivFetchError(RuntimeError):
    """Raised when live arXiv API request fails or times out."""


def _load_local_lookup(parquet_path: Path) -> dict[str, dict[str, Any]]:
    key = str(parquet_path.resolve())
    if key in _LOCAL_LOOKUP_CACHE:
        return _LOCAL_LOOKUP_CACHE[key]
    if not parquet_path.exists():
        return {}
    df = pd.read_parquet(
        parquet_path,
        columns=["arxiv_id", "title", "abstract", "year", "split", "labels", "primary"],
    )
    table: dict[str, dict[str, Any]] = {}
    for row in df.itertuples(index=False):
        table[str(row.arxiv_id)] = {
            "arxiv_id": str(row.arxiv_id),
            "title": str(row.title),
            "abstract": str(row.abstract),
            "year": int(row.year),
            "split": str(row.split),
            "labels": list(row.labels),
            "primary": str(row.primary),
        }
    _LOCAL_LOOKUP_CACHE[key] = table
    return table


def lookup_local_paper(
    arxiv_id: str,
    processed_parquet: str | Path = "data/processed/papers_v1.parquet",
) -> dict[str, Any] | None:
    """Look up normalized arXiv ID in local frozen dataset."""
    norm_id = parse_arxiv_id(arxiv_id)
    path = resolve_project_path(processed_parquet)
    return _load_local_lookup(path).get(norm_id)


def fetch_arxiv(
    raw_id: str,
    *,
    processed_parquet: str | Path = "data/processed/papers_v1.parquet",
    timeout_sec: float = 8.0,
    min_interval_sec: float = 3.0,
    allow_network: bool = True,
) -> dict[str, Any]:
    """Fetch paper metadata by arXiv ID: local DB first, then arXiv Atom API with 8s timeout."""
    norm_id = parse_arxiv_id(raw_id)
    local = lookup_local_paper(norm_id, processed_parquet=processed_parquet)
    if local is not None:
        return {
            "source": "local_db",
            "arxiv_id": norm_id,
            "title": local["title"],
            "abstract": local["abstract"],
            "year": local["year"],
            "is_post_2025": local["year"] >= 2025,
            "known_paper": {
                "split": local["split"],
                "labels": list(local["labels"]),
                "primary": local["primary"],
            },
            "url": f"https://arxiv.org/abs/{norm_id}",
        }

    if not allow_network:
        raise ArxivFetchError("离线模式下本地数据集未收录该 arXiv 编号，请手动粘贴标题与摘要。")

    # Polite rate limiting (>= 3s between live arXiv API calls)
    global _LAST_REQUEST_TS
    with _RATE_LOCK:
        now = time.monotonic()
        wait = min_interval_sec - (now - _LAST_REQUEST_TS)
        if wait > 0 and _LAST_REQUEST_TS > 0:
            time.sleep(wait)
        _LAST_REQUEST_TS = time.monotonic()

    url = f"https://export.arxiv.org/api/query?id_list={urllib.parse.quote(norm_id)}"
    req = urllib.request.Request(url, headers={"User-Agent": "MathArXiv-Lens/1.0 (course-project)"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            xml_bytes = resp.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ArxivFetchError(f"联网拉取 arXiv 失败或超时（{timeout_sec:.0f}s）：{exc}。请改为手动粘贴标题和摘要。") from exc

    try:
        root = ET.fromstring(xml_bytes)
        entry = root.find("atom:entry", _ATOM_NS)
        if entry is None:
            raise ArxivFetchError(f"arXiv API 未返回论文 {norm_id} 的记录。")
        title = " ".join((entry.findtext("atom:title", "", _ATOM_NS) or "").split())
        abstract = " ".join((entry.findtext("atom:summary", "", _ATOM_NS) or "").split())
        published = (entry.findtext("atom:published", "", _ATOM_NS) or "").strip()
        if not title or not abstract or title.lower() == "error":
            raise ArxivFetchError(f"未找到有效 arXiv 论文：{norm_id}")
        year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
    except ArxivFetchError:
        raise
    except Exception as exc:
        raise ArxivFetchError(f"解析 arXiv API 响应失败：{exc}") from exc

    return {
        "source": "arxiv_api",
        "arxiv_id": norm_id,
        "title": title,
        "abstract": abstract,
        "year": year,
        "is_post_2025": bool(year is not None and year >= 2025),
        "known_paper": None,
        "url": f"https://arxiv.org/abs/{norm_id}",
    }
