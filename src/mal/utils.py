"""Shared utilities: hashing, seeding, JSON sanitization, timing, git metadata."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Iterator

import numpy as np


SHANGHAI_TZ = timezone(timedelta(hours=8))


def now_iso() -> str:
    """Return current ISO-8601 timestamp in UTC+08:00."""
    return datetime.now(SHANGHAI_TZ).isoformat(timespec="seconds")


def file_hash(path: str | Path, algo: str = "sha256", chunk_size: int = 8 * 1024 * 1024) -> str:
    """Stream-compute file hash (sha1 or sha256)."""
    h = hashlib.new(algo)
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha1_of(path: str | Path) -> str:
    """Compute SHA1 hex digest of a file."""
    return file_hash(path, algo="sha1")


def sha256_of(path: str | Path) -> str:
    """Compute SHA256 hex digest of a file."""
    return file_hash(path, algo="sha256")


def text_sha1(text: str, *, preserve_case: bool = False) -> str:
    """Compute SHA1 for text.

    - preserve_case=False: normalized lowercase hash ONLY for dataset deduplication.
    - preserve_case=True: exact case-preserving hash (`raw_text_sha1`) for inference caches.
    """
    if not preserve_case:
        norm = " ".join(text.split()).lower()
    else:
        norm = text
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def to_native(obj: Any) -> Any:
    """Recursively convert numpy/Path/set values into JSON-safe native Python types."""
    if isinstance(obj, dict):
        return {str(k): to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_native(v) for v in obj]
    if isinstance(obj, set):
        return [to_native(v) for v in sorted(obj)]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return [to_native(v) for v in obj.tolist()]
    return obj


def write_json(path: str | Path, payload: Any, *, indent: int = 2) -> Path:
    """Write JSON after converting all values to native Python types."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(to_native(payload), f, ensure_ascii=False, indent=indent)
        f.write("\n")
    return out


def read_json(path: str | Path) -> Any:
    """Read UTF-8 JSON file."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def get_git_commit(cwd: str | Path | None = None) -> str:
    """Return short HEAD git commit hash, or 'unknown' if unavailable."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def get_git_tags_at_head(cwd: str | Path | None = None) -> list[str]:
    """Return list of git tags pointing at HEAD."""
    try:
        res = subprocess.run(
            ["git", "tag", "--points-at", "HEAD"],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            check=True,
        )
        return [line.strip() for line in res.stdout.splitlines() if line.strip()]
    except Exception:
        return []


def set_seed(seed: int, *, deterministic: bool = True) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_env_versions() -> dict[str, str]:
    """Return runtime library version dictionary."""
    versions: dict[str, str] = {}
    for mod_name, key in [
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("sklearn", "sklearn"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("gensim", "gensim"),
    ]:
        try:
            mod = __import__(mod_name)
            versions[key] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            versions[key] = "not-installed"
    return versions


@contextmanager
def timer_ms() -> Iterator[dict[str, float]]:
    """Context manager recording elapsed wall time in milliseconds."""
    box = {"ms": 0.0}
    t0 = time.perf_counter()
    try:
        yield box
    finally:
        box["ms"] = (time.perf_counter() - t0) * 1000.0
