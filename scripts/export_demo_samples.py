"""Select ten distinct §5.5 examples from ID-aligned frozen Test predictions."""

from __future__ import annotations

from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from mal.config import project_root
from mal.data.build_dataset import load_split, make_primary_indices
from mal.evaluation.metrics import _threshold_vector
from mal.utils import read_json, write_json

if __package__:
    from .download_release import MANIFEST, locked_runs
else:
    from download_release import MANIFEST, locked_runs


def aligned_scores(test: pd.DataFrame, predictions: pd.DataFrame, labels: list[str]) -> np.ndarray:
    ids = pd.Index(test.arxiv_id)
    indexed = predictions.set_index("arxiv_id")
    if (not ids.is_unique or not indexed.index.is_unique or len(indexed) != len(ids)
            or not ids.isin(indexed.index).all() or not test.split.eq("test").all()):
        raise ValueError("Expected exactly one prediction per frozen Test arxiv_id")
    scores = indexed.loc[ids, labels].to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite Test score")
    return scores


def scibert_predictions(outputs: Path, test: pd.DataFrame) -> tuple[dict, dict[str, np.ndarray]]:
    models = outputs / "models"
    run = locked_runs(read_json(outputs / MANIFEST))["scibert"]
    meta = read_json(models / run / "meta.json")
    if meta["run_id"] != run or meta["model_type"] != "scibert":
        raise ValueError(f"Expected locked SciBERT run {run}")
    variant = meta["text_variant"]
    other = {"keep": "strip", "strip": "keep"}[variant]
    paths = {variant: models / run / "predictions_test.parquet"}
    candidates = []
    for path in models.glob("*/meta.json"):
        match = read_json(path)
        if (match.get("is_smoke") or match.get("is_ablation_pilot")
                or match["model_type"] != "scibert" or match["text_variant"] != other
                or match["seed"] != meta["seed"] or match.get("exp_id") != meta.get("exp_id")):
            continue
        pred = path.with_name("predictions_test.parquet")
        if pred.is_file():
            ap = match.get("val_metrics", {}).get("macro_ap", 0)
            candidates.append((-float(ap), pred))
    if candidates:
        paths[other] = min(candidates)[1]
    return meta, {
        key: aligned_scores(test, pd.read_parquet(path), meta["labels"])
        for key, path in paths.items()
    }


def select_demo_samples(test: pd.DataFrame, meta: dict, scores: np.ndarray,
                        paired_scores: np.ndarray | None = None) -> list[dict]:
    """Scores and optional opposite-variant scores are in Test and meta label order."""
    labels = np.asarray(meta["labels"])
    thresholds = _threshold_vector(meta["thresholds"], labels).clip(.05, .95)
    predicted = scores >= thresholds
    top = labels[scores.argmax(axis=1)]
    primary = make_primary_indices(test, list(labels))
    true_scores = scores[np.arange(len(test)), primary]
    rows = list(test.itertuples(index=False))
    single, multi, wrong = [], [], []
    for i, row in enumerate(rows):
        if row.split != "test":
            raise ValueError("Demo papers must be from Test")
        hits = set(labels[predicted[i]])
        if len(row.labels) == 1 and hits == {row.primary} and top[i] == row.primary:
            single.append(i)
        if len(row.labels) >= 2 and hits.issuperset(row.labels):
            multi.append(i)
        if top[i] != row.primary:
            wrong.append(i)

    # Frequent directional confusions serve as an empirical proxy for adjacent branches.
    frequency = Counter((rows[i].primary, top[i]) for i in wrong)

    def aid(i):
        return rows[i].arxiv_id

    single.sort(key=lambda i: (-true_scores[i], aid(i)))
    multi.sort(key=lambda i: (top[i] != rows[i].primary, -true_scores[i], aid(i)))
    wrong.sort(key=lambda i: (top[i] in rows[i].labels, -frequency[rows[i].primary, top[i]],
                              -true_scores[i], aid(i)))
    cutoff = test.latex_count.quantile(.95)
    dense = [i for i, r in enumerate(rows) if r.latex_count >= cutoff and r.latex_count > 0]
    prose = [i for i, r in enumerate(rows) if r.latex_count == 0]
    delta = np.zeros(len(rows)) if paired_scores is None else abs(
        true_scores - paired_scores[np.arange(len(rows)), primary]
    )
    dense.sort(key=lambda i: (-delta[i], -rows[i].latex_count, aid(i)))
    prose.sort(key=lambda i: (-true_scores[i], aid(i)))

    # Reserve the scarce slots first. At most nine better candidates for either
    # could be occupied by other slots. Prefer multi hits that leave errors free.
    for d, p in product(dense[:10], prose[:10]):
        branches = {}
        for i in single:
            if i not in (d, p):
                branches.setdefault(rows[i].primary, i)
            if len(branches) == 3:
                break
        cross = [i for i in multi if i not in (d, p)][:3]
        errors = [i for i in wrong if i not in (d, p) and i not in cross][:2]
        if len(branches) == 3 and len(cross) == 3 and len(errors) == 2:
            break
    else:
        raise ValueError("Cannot fill ten distinct §5.5 demo slots from frozen Test predictions")

    selected = [*branches.values(), *cross, *errors, d, p]
    tags = ["单学科典型"] * 3 + ["跨学科"] * 3 + ["易错"] * 2 + ["公式密集", "无公式"]
    return [
        {
            "id": f"{number:02d}", "category_tag": tag, "arxiv_id": aid(i),
            "title": rows[i].title, "abstract": rows[i].abstract, "year": int(rows[i].year),
            "primary": rows[i].primary, "labels": list(rows[i].labels),
            "latex_count": int(rows[i].latex_count), "url": f"https://arxiv.org/abs/{aid(i)}",
            "true_primary": rows[i].primary, "predicted_by_rep": labels[predicted[i]].tolist(),
        }
        for number, (tag, i) in enumerate(zip(tags, selected), 1)
    ]


def main() -> None:
    root = project_root()
    test = load_split("test")
    meta, variants = scibert_predictions(root / "outputs", test)
    scores = variants.pop(meta["text_variant"])
    samples = select_demo_samples(test, meta, scores, next(iter(variants.values()), None))
    print(write_json(root / "demo_samples/samples.json", samples))


if __name__ == "__main__":
    main()
