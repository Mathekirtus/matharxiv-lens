"""Streaming filter for Kaggle Cornell-University/arxiv JSONL metadata snapshot (P0-01, P1-10)."""

from __future__ import annotations

import email.utils
import hashlib
import json
import re
import time
from datetime import date
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from mal.utils import now_iso, read_json, write_json

_VERSION_SUFFIX_RE = re.compile(r"v\d+$")


def strip_arxiv_version(arxiv_id: str) -> str:
    """Strip trailing version suffix (e.g., 2301.01234v2 -> 2301.01234)."""
    return _VERSION_SUFFIX_RE.sub("", (arxiv_id or "").strip())


def parse_rfc2822_date(date_str: str | None) -> date | None:
    """Parse arXiv `versions[*].created` RFC-2822 timestamp into a calendar date."""
    if not date_str:
        return None
    try:
        dt = email.utils.parsedate_to_datetime(date_str)
        return dt.date()
    except Exception:
        return None


def parse_versions_dates(versions: list[dict[str, Any]] | None) -> tuple[date | None, date | None, int]:
    """Extract (first_date, last_version_date, version_count) from arXiv `versions` list."""
    if not versions:
        return None, None, 0
    first_dt = parse_rfc2822_date(versions[0].get("created"))
    last_dt = parse_rfc2822_date(versions[-1].get("created"))
    if last_dt is None:
        last_dt = first_dt
    return first_dt, last_dt, len(versions)


def format_authors_parsed(authors_parsed: Any) -> list[str]:
    """Convert arXiv `authors_parsed` list-of-lists into canonical normalized author strings."""
    if not isinstance(authors_parsed, list):
        return []
    out: list[str] = []
    for entry in authors_parsed:
        if isinstance(entry, list) and entry:
            parts = [str(p).strip() for p in entry[:2] if str(p).strip()]
            if parts:
                out.append(", ".join(parts).lower())
        elif isinstance(entry, str) and entry.strip():
            out.append(entry.strip().lower())
    return out


def is_math_record(categories_raw: str, alias_keys: set[str]) -> bool:
    """Return True if any category starts with 'math.' or belongs to configured alias keys."""
    if not categories_raw:
        return False
    for tok in categories_raw.split():
        if tok.startswith("math.") or tok in alias_keys:
            return True
    return False


_INTERIM_SCHEMA = pa.schema(
    [
        ("arxiv_id", pa.string()),
        ("title", pa.string()),
        ("abstract", pa.string()),
        ("categories_raw", pa.string()),
        ("first_date", pa.date32()),
        ("last_version_date", pa.date32()),
        ("version_count", pa.int32()),
        ("authors_parsed", pa.list_(pa.string())),
    ]
)


def stream_filter_math_snapshot(
    raw_json_path: str | Path,
    interim_parquet_path: str | Path,
    *,
    aliases: dict[str, str],
    raw_meta_output: str | Path,
    filter_report_output: str | Path,
    spotcheck_output: str | Path | None = None,
    batch_size: int = 50_000,
    kaggle_view_json: str | Path | None = None,
) -> dict[str, Any]:
    """Stream raw arXiv JSONL, compute raw file SHA256 in-pass, and write math_all.parquet."""
    raw_path = Path(raw_json_path)
    out_parquet = Path(interim_parquet_path)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)

    alias_keys = set(aliases.keys())
    sha256 = hashlib.sha256()
    file_bytes = raw_path.stat().st_size

    total_lines = 0
    math_kept = 0
    parse_errors = 0
    missing_date = 0
    spotcheck_rows: list[dict[str, Any]] = []

    buf: dict[str, list[Any]] = {name: [] for name in _INTERIM_SCHEMA.names}
    t0 = time.perf_counter()

    writer = pq.ParquetWriter(out_parquet, _INTERIM_SCHEMA, compression="snappy")
    try:
        with raw_path.open("rb") as f:
            for raw_line in f:
                sha256.update(raw_line)
                total_lines += 1
                if not raw_line.strip():
                    continue
                try:
                    rec = json.loads(raw_line)
                except Exception:
                    parse_errors += 1
                    continue

                cats = rec.get("categories") or ""
                if not is_math_record(cats, alias_keys):
                    continue

                first_dt, last_dt, v_count = parse_versions_dates(rec.get("versions"))
                if first_dt is None:
                    missing_date += 1
                    continue

                aid = strip_arxiv_version(str(rec.get("id", "")))
                if not aid:
                    parse_errors += 1
                    continue

                title = " ".join(str(rec.get("title") or "").split())
                abstract = " ".join(str(rec.get("abstract") or "").split())
                authors = format_authors_parsed(rec.get("authors_parsed"))

                buf["arxiv_id"].append(aid)
                buf["title"].append(title)
                buf["abstract"].append(abstract)
                buf["categories_raw"].append(cats.strip())
                buf["first_date"].append(first_dt)
                buf["last_version_date"].append(last_dt)
                buf["version_count"].append(int(v_count))
                buf["authors_parsed"].append(authors)
                math_kept += 1

                if len(spotcheck_rows) < 20 and first_dt.year >= 2020 and " " in cats.strip():
                    spotcheck_rows.append(
                        {
                            "arxiv_id": aid,
                            "categories_raw": cats.strip(),
                            "first_cat": cats.strip().split()[0],
                            "first_date": first_dt.isoformat(),
                            "last_version_date": last_dt.isoformat() if last_dt else None,
                            "version_count": int(v_count),
                            "title": title[:140],
                        }
                    )

                if len(buf["arxiv_id"]) >= batch_size:
                    table = pa.Table.from_pydict(buf, schema=_INTERIM_SCHEMA)
                    writer.write_table(table)
                    buf = {name: [] for name in _INTERIM_SCHEMA.names}

                if total_lines % 500_000 == 0:
                    elapsed = time.perf_counter() - t0
                    print(
                        f"[filter_math] lines={total_lines:,}, math_kept={math_kept:,}, "
                        f"elapsed={elapsed:.1f}s",
                        flush=True,
                    )

        if buf["arxiv_id"]:
            table = pa.Table.from_pydict(buf, schema=_INTERIM_SCHEMA)
            writer.write_table(table)
    finally:
        writer.close()

    elapsed_sec = time.perf_counter() - t0
    raw_sha256 = sha256.hexdigest()

    kaggle_meta: dict[str, Any] = {}
    if kaggle_view_json and Path(kaggle_view_json).exists():
        try:
            view = read_json(kaggle_view_json)
            kaggle_meta = {
                "kaggle_ref": view.get("ref") or "Cornell-University/arxiv",
                "current_version_number": view.get("currentVersionNumber"),
                "last_updated": view.get("lastUpdated"),
                "license_name": view.get("licenseName"),
                "total_bytes_reported": view.get("totalBytes"),
            }
        except Exception:
            kaggle_meta = {"kaggle_ref": "Cornell-University/arxiv"}

    raw_snapshot_meta = {
        "source": "Kaggle Cornell-University/arxiv",
        "license": "CC0 1.0 Public Domain (metadata only)",
        "file_name": raw_path.name,
        "file_bytes": int(file_bytes),
        "file_gb": round(file_bytes / (1024**3), 4),
        "sha256": raw_sha256,
        "recorded_at": now_iso(),
        **kaggle_meta,
    }
    write_json(raw_meta_output, raw_snapshot_meta)

    filter_report = {
        "total_lines": int(total_lines),
        "math_kept": int(math_kept),
        "parse_errors": int(parse_errors),
        "missing_date": int(missing_date),
        "elapsed_sec": round(elapsed_sec, 2),
        "interim_parquet_bytes": int(out_parquet.stat().st_size),
        "raw_snapshot_sha256": raw_sha256,
        "recorded_at": now_iso(),
    }
    write_json(filter_report_output, filter_report)

    if spotcheck_output is not None:
        write_json(spotcheck_output, spotcheck_rows)

    return filter_report
