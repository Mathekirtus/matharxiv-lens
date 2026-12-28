"""Build both production indexes and evaluate frozen Test queries offline."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from mal.config import project_root
from mal.data.build_dataset import load_dataset
from mal.data.clean import combine_title_abstract
from mal.models.loader import load_classifier
from mal.retrieval.eval import evaluate_six_baselines, export_retrieval_spotcheck
from mal.retrieval.index import SciBertPcaIndex, TfidfSparseIndex
from mal.utils import read_json, write_json

if __package__:
    from .download_release import ARCHIVES, MANIFEST, locked_runs
else:
    from download_release import ARCHIVES, MANIFEST, locked_runs


def representative_dirs(outputs: Path) -> dict[str, Path]:
    models = outputs / "models"
    if (outputs / MANIFEST).exists():
        runs = locked_runs(read_json(outputs / MANIFEST))
    else:
        # Mirror select_release_models.py, including its deterministic tie break.
        best = {}
        for path in models.glob("*/meta.json"):
            meta = read_json(path)
            if meta.get("is_smoke") or meta.get("is_ablation_pilot"):
                continue
            kind = meta["model_type"]
            candidate = (-float(meta["val_metrics"]["macro_ap"]), meta["run_id"])
            if kind not in best or candidate < best[kind]:
                best[kind] = candidate
        runs = {kind: run for kind, (_, run) in best.items()}
    missing = ARCHIVES.keys() - runs.keys()
    if missing:
        raise ValueError(f"Missing representative models: {sorted(missing)}")
    return {kind: models / runs[kind] for kind in ARCHIVES}


def export_topics(index: SciBertPcaIndex, summary: Path, cluster: bool) -> None:
    frame = index.lib_df[["arxiv_id", "title", "year", "split", "primary"]].copy()
    frame[["pc1", "pc2"]] = index.coords_2d
    shuffled = frame.sort_values("arxiv_id").sample(frac=1, random_state=2026)
    sample = shuffled.groupby("primary").head(200).head(2400)
    sample.to_csv(summary / "topic_map_sample.csv", index=False)
    if cluster:
        groups = KMeans(n_clusters=12, random_state=42, n_init=10).fit_predict(
            index.vectors_fp16.astype(np.float32)
        )
        write_json(summary / "clustering_metrics.json", {
            "k": 12, "n_library": len(frame),
            "ari": adjusted_rand_score(frame.primary, groups),
            "nmi": normalized_mutual_info_score(frame.primary, groups),
        })


def export_spotcheck(semantic, sparse, test: pd.DataFrame, summary: Path) -> None:
    # Keep the original 'retrieved' field for SciBERT and attach the keyword hits.
    with TemporaryDirectory(dir=summary) as tmp:
        records = export_retrieval_spotcheck(semantic, test, Path(tmp) / "scibert.json")
        keywords = export_retrieval_spotcheck(sparse, test, Path(tmp) / "tfidf.json")
    for record, other in zip(records, keywords, strict=True):
        if record["arxiv_id"] != other["arxiv_id"]:
            raise ValueError("Spotcheck query IDs differ")
        record["retrieved_tfidf"] = other["retrieved"]
    write_json(summary / "retrieval_spotcheck_20.json", records)


def build_indexes(df: pd.DataFrame, outputs: Path, *, device="auto", cluster=True) -> None:
    runs = representative_dirs(outputs)
    summary = outputs / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    train, val, test = (df.loc[df.split == split] for split in ("train", "val", "test"))
    if df.arxiv_id.duplicated().any() or any(part.empty for part in (train, val, test)):
        raise ValueError("Expected disjoint, nonempty Train, Val and Test splits")
    lib = pd.concat([train, val], ignore_index=True)
    train_mask = lib.split.eq("train").to_numpy(dtype=bool)
    test = test.reset_index(drop=True)

    def texts(part):
        return [combine_title_abstract(t, a) for t, a in zip(part.title, part.abstract)]

    library, queries = texts(lib), texts(test)
    cnn = load_classifier(runs["textcnn"], device=device)
    cnn_lib, cnn_query = cnn.embed(library), cnn.embed(queries)
    del cnn
    bert = load_classifier(runs["scibert"], device=device)
    bert_lib, bert_query = bert.embed(library), bert.embed(queries)
    semantic = SciBertPcaIndex(bert).fit(bert_lib, lib, train_mask=train_mask)
    tfidf = load_classifier(runs["tfidf_lr"])
    tfidf_lib, tfidf_query = tfidf.embed(library), tfidf.embed(queries)
    sparse = TfidfSparseIndex(tfidf).fit(tfidf_lib, lib)
    paths = {idx.index_id: idx.save(outputs / "index") for idx in (semantic, sparse)}
    export_spotcheck(semantic, sparse, test, summary)
    export_topics(semantic, summary, cluster)
    del semantic, sparse, tfidf, bert

    rows = evaluate_six_baselines(
        lib, test, tfidf_lib, tfidf_query, cnn_lib, cnn_query, bert_lib, bert_query,
        train_mask=train_mask, k=5,
    )
    write_json(summary / "retrieval_baselines_eval.json", {
        "k": 5, "n_library": len(lib), "n_queries": len(test),
        "index_sizes_mb": {key: path.stat().st_size / 1_000_000 for key, path in paths.items()},
        "baselines": [
            {key: row[key] for key in ("name", "label_p_at_k", "primary_p_at_k")}
            for row in rows
        ],
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--skip-clustering", action="store_true")
    args = parser.parse_args()
    build_indexes(load_dataset(), project_root() / "outputs",
                  device=args.device, cluster=not args.skip_clustering)


if __name__ == "__main__":
    main()
