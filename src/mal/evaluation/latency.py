"""Batch-one classifier latency, including the classifier's own preprocessing."""

from __future__ import annotations

from time import perf_counter

import numpy as np


def measure_latency(clf, sample_texts, warmup=10, repeats=100, sync_cuda=True) -> dict:
    texts = list(sample_texts)
    if not texts or warmup < 0 or repeats < 1:
        raise ValueError("Expected texts, nonnegative warmup and positive repeats")
    sync = None
    if sync_cuda:
        try:
            import torch
        except ImportError:
            pass
        else:
            if torch.cuda.is_available():
                sync = torch.cuda.synchronize

    for i in range(warmup):
        clf.predict_proba([texts[i % len(texts)]])
    timings = []
    for i in range(repeats):
        batch = [texts[i % len(texts)]]
        if sync:
            sync()
        start = perf_counter()
        clf.predict_proba(batch)
        if sync:
            sync()
        timings.append((perf_counter() - start) * 1000)
    return {
        "median_ms": float(np.median(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
        "mean_ms": float(np.mean(timings)),
        "n_repeats": int(repeats),
    }
