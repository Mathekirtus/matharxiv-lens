"""Shared pytest fixtures and conditional markers for gpu/data tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from mal.config import resolve_project_path
from mal.utils import read_json


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    parquet_path = resolve_project_path("data/processed/papers_v1.parquet")
    has_data = parquet_path.exists()
    try:
        import torch

        has_gpu = torch.cuda.is_available()
    except Exception:
        has_gpu = False

    skip_data = pytest.mark.skip(reason="papers_v1.parquet not generated yet")
    skip_gpu = pytest.mark.skip(reason="CUDA GPU not available")

    for item in items:
        if "data" in item.keywords and not has_data:
            item.add_marker(skip_data)
        if "gpu" in item.keywords and not has_gpu:
            item.add_marker(skip_gpu)


@pytest.fixture(scope="session")
def parquet_path() -> Path:
    return resolve_project_path("data/processed/papers_v1.parquet")


@pytest.fixture(scope="session")
def df(parquet_path: Path) -> pd.DataFrame:
    return pd.read_parquet(parquet_path)


@pytest.fixture(scope="session")
def label_cfg() -> dict:
    return read_json(resolve_project_path("data/processed/label_config.json"))


@pytest.fixture(scope="session")
def split_stats() -> dict:
    return read_json(resolve_project_path("data/processed/split_stats.json"))
