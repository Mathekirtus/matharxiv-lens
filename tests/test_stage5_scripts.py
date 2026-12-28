"""Offline stage-5 checks. All writes use disposable synthetic fixtures."""

from __future__ import annotations

import io
import tarfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from mal.utils import read_json, sha256_of, write_json
from scripts import build_indexes as build
from scripts import download_release as release
from scripts import export_demo_samples as demo
from scripts import failure_analysis as failure


@pytest.fixture
def staged(tmp_path):
    outputs = tmp_path / "source"
    target = tmp_path / "target"
    reps = []
    for kind, files in {
        "scibert": ["hf/config.json", "hf/model_arch.json", "hf/model.safetensors",
                    "hf/tokenizer.json"],
        "textcnn": ["model_arch.json", "vocab.json", "textcnn.pt"],
        "tfidf_lr": ["model.joblib"],
    }.items():
        rep = {"model_type": kind, "run_id": f"{kind}_keep_s42"}
        reps.append(rep)
        run = outputs / "models" / rep["run_id"]
        write_json(run / "meta.json", rep)
        for name in [*files, "svd.joblib"]:
            path = run / "weights" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
        (run / "predictions_test.parquet").write_bytes(b"private")
    (outputs / "index").mkdir()
    for name in release.INDEXES:
        (outputs / "index" / name).write_bytes(name.encode())
    write_json(outputs / release.MANIFEST, {"representatives": reps, "release_artifacts": []})
    release.stage_local(outputs)
    manifest = read_json(outputs / release.MANIFEST)
    assert manifest["representatives"] == reps
    write_json(target / release.MANIFEST, manifest)
    return outputs / "release_stage", target


@pytest.mark.parametrize("remote", [False, True])
def test_stage_and_install(staged, remote, monkeypatch):
    stage, target = staged
    manifest = read_json(target / release.MANIFEST)
    assert {p.name for p in stage.iterdir()} == set(release.ASSETS)
    for asset in manifest["release_artifacts"]:
        path = stage / asset["filename"]
        assert asset["sha256"] == sha256_of(path)
        assert asset["size_mb"] == path.stat().st_size / 1_000_000
    if remote:
        def fetch(url, timeout):
            assert url.startswith("https://github.com/owner/repo/releases/download/v1.0/")
            return (stage / url.rsplit("/", 1)[1]).open("rb")

        monkeypatch.setattr(release, "urlopen", fetch)
        release.install_release(target, repo="owner/repo", tag="v1.0")
    else:
        release.install_release(target, from_local=stage)
    for rep in manifest["representatives"]:
        run = target / "models" / rep["run_id"]
        assert read_json(run / "meta.json") == rep
        for name in release.WEIGHTS[rep["model_type"]]:
            assert (run / "weights" / name).read_bytes() == name.encode()
    for name in release.INDEXES:
        assert (target / "index" / name).read_bytes() == name.encode()
    assert not list(target.rglob("svd.joblib"))
    assert not list(target.rglob("*.parquet"))


@pytest.mark.parametrize("name", release.ASSETS)
def test_reject_tampering_before_install(staged, name):
    stage, target = staged
    (stage / name).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA256"):
        release.install_release(target, from_local=stage)
    assert not (target / "models").exists() and not (target / "index").exists()


@pytest.mark.parametrize("member", ["../escape", r"..\escape", "/absolute", "link"])
def test_reject_unsafe_tar_even_with_matching_hash(staged, member):
    stage, target = staged
    name = release.ARCHIVES["scibert"]
    with tarfile.open(stage / name, "w:gz") as archive:
        entry = tarfile.TarInfo(member)
        if member == "link":
            entry.name = "scibert_keep_s42/meta.json"
            entry.type = tarfile.SYMTYPE
            entry.linkname = "../../escape"
        archive.addfile(entry, io.BytesIO())
    manifest = read_json(target / release.MANIFEST)
    for row in manifest["release_artifacts"]:
        if row["filename"] == name:
            row["sha256"] = sha256_of(stage / name)
    write_json(target / release.MANIFEST, manifest)
    with pytest.raises(ValueError, match="Unsafe"):
        release.install_release(target, from_local=stage)
    assert not (target / "models").exists()
    assert not list(target.rglob("escape"))


def synthetic_test():
    labels = ["A", "B", "C", "AB", "AC", "ABC", "A", "C", "A", "B", "AB"]
    test = pd.DataFrame([
        dict(arxiv_id=f"id{i}", title=f"graph {i}", abstract="ring theory", split="test",
             year=2024, primary=ls[0], labels=np.array(list(ls)), authors_parsed=[f"name{i}"],
             latex_count=100 if i == 8 else 0 if i == 9 else 1)
        for i, ls in enumerate(labels)
    ])
    scores = np.array([[.9 if c in ls else .1 for c in "ABC"] for ls in labels])
    scores[6:8] = [.1, .8, .2]
    scores[10, 1] = .6  # Below the B threshold even though above 0.5.
    meta = {"labels": list("ABC"), "thresholds": {"C": .5, "B": .7, "A": .5}}
    return test, meta, scores


def test_demo_selection_and_alignment():
    test, meta, scores = synthetic_test()
    preds = pd.DataFrame(scores, columns=meta["labels"]).assign(arxiv_id=test.arxiv_id)
    samples = demo.select_demo_samples(test, meta, scores)
    reverse = test.iloc[::-1]
    aligned = demo.aligned_scores(reverse, preds, meta["labels"])
    assert demo.select_demo_samples(reverse, meta, aligned) == samples
    assert [s["id"] for s in samples] == [f"{i:02d}" for i in range(1, 11)]
    assert len({s["arxiv_id"] for s in samples}) == 10
    assert {s["primary"] for s in samples[:3]} == set("ABC")
    assert all(s["labels"] == s["predicted_by_rep"] for s in samples[:3])
    for s in samples[3:6]:
        assert len(s["labels"]) >= 2 and set(s["labels"]) <= set(s["predicted_by_rep"])
    assert {s["arxiv_id"] for s in samples[6:8]} == {"id6", "id7"}
    assert samples[8]["latex_count"] >= test.latex_count.quantile(.95)
    assert samples[9]["latex_count"] == 0
    with pytest.raises(ValueError, match="arxiv_id"):
        demo.aligned_scores(test, preds.iloc[:-1], meta["labels"])
    preds.loc[0, "arxiv_id"] = preds.arxiv_id.iat[1]
    with pytest.raises(ValueError, match="arxiv_id"):
        demo.aligned_scores(test, preds, meta["labels"])


def test_paired_predictions_and_failure_metrics(tmp_path):
    test, meta, scores = synthetic_test()
    runs = [("strip", 42), ("keep", 7), ("keep", 42)]
    for variant, seed in runs:
        run = f"{variant}_{seed}"
        info = dict(meta, model_type="scibert", run_id=run, text_variant=variant, seed=seed)
        folder = tmp_path / "models" / run
        write_json(folder / "meta.json", info)
        if variant == "strip":
            write_json(tmp_path / release.MANIFEST, {"representatives": [info]})
        values = scores.copy()
        if variant == "keep":
            values -= .08 if seed == 42 else .05
            values[8, 0] = .91
        preds = pd.DataFrame(values, columns=meta["labels"]).assign(arxiv_id=test.arxiv_id)
        preds.iloc[::-1].to_parquet(folder / "predictions_test.parquet", index=False)
    rep, variants = demo.scibert_predictions(tmp_path, test)
    assert rep["text_variant"] == "strip"
    np.testing.assert_allclose(variants["strip"], scores)
    cases = failure.formula_sensitive(test, meta["labels"], variants)
    assert len(cases) == 10
    assert cases[0]["delta"] == pytest.approx(-.08) and cases[-1]["delta"] > 0
    pairs, examples = failure.confusion_analysis(test, meta["labels"], scores)
    assert len(examples) == len(pairs) == 2
    assert pairs[0]["rate"] == 1 / (test.primary == pairs[0]["true_primary"]).sum()
    overlap = failure.author_overlap(test.iloc[:3], test, meta, scores)
    assert overlap["fraction"] == 3 / len(test)
    assert overlap["overlap"]["macro_f1"] == 1


def test_build_indexes_offline(tmp_path, monkeypatch):
    for kind in release.ARCHIVES:
        for run, ap in [("best", .8), ("worst", .1), ("smoke", 1)]:
            name = f"{kind}_{run}"
            write_json(tmp_path / "models" / name / "meta.json", {
                "run_id": name, "model_type": kind, "val_metrics": {"macro_ap": ap},
                "is_smoke": run == "smoke",
            })
    data = pd.DataFrame([
        dict(arxiv_id=str(i), title=str(i), abstract="rings", year=2024, split=split,
             primary=str(i % 3), labels=[str(i % 3)])
        for i, split in enumerate(["val"] * 6 + ["test"] * 21 + ["train"] * 15)
    ])
    vectors = np.random.default_rng(42).normal(size=(len(data), 8)).astype(np.float32)

    def load(path, **kwargs):
        assert path.name.endswith("_best")

        def embed(texts):
            matrix = vectors[[int(t.split()[0]) for t in texts]]
            return csr_matrix(matrix) if path.name.startswith("tfidf") else matrix

        return SimpleNamespace(embed=embed)

    monkeypatch.setattr(build, "load_classifier", load)
    with threadpool_limits(limits=1):
        build.build_indexes(data, tmp_path)
    summary = tmp_path / "summary"
    index = build.SciBertPcaIndex.load(tmp_path / "index")
    np.testing.assert_allclose(index.pca_mean, vectors[-15:].mean(axis=0), atol=1e-6)
    report = read_json(summary / "retrieval_baselines_eval.json")
    assert report["n_library"] == report["n_queries"] == 21
    assert len(report["baselines"]) == 6
    assert all(set(row) == {"name", "label_p_at_k", "primary_p_at_k"} for row in report["baselines"])
    spot = read_json(summary / "retrieval_spotcheck_20.json")
    assert len(spot) == 20
    review = failure.retrieval_offtopic(spot)
    assert review["scibert"]["n_hits"] == review["tfidf"]["n_hits"] == 100
    assert read_json(summary / "clustering_metrics.json")["k"] == 12
    sample = pd.read_csv(summary / "topic_map_sample.csv")
    assert set(sample.split) == {"train", "val"}
    assert len(sample) == 21


def test_faithfulness_masks_five_units_without_retokenizing():
    import torch
    from mal.data.clean import clean_text

    calls = []

    class Tokenizer:
        mask_token_id = 0

        def __call__(self, text, **kwargs):
            assert text == "a b c d e f g h" and not calls
            offsets = [(0, 0)] + [(i, i + 1) for i in range(0, len(text), 2)] + [(0, 0)]
            return {
                "input_ids": torch.arange(1, 11)[None, :],
                "attention_mask": torch.ones(1, 10),
                "offset_mapping": torch.tensor([offsets]),
            }

    def predict(ids, attention):
        calls.append(ids)
        assert (attention == 1).all() and ids.shape == attention.shape
        assert (ids[:, [0, -1]] == torch.tensor([1, 10])).all()
        score = ids.sum(dim=1).numpy() / 55.
        return np.column_stack([1 - score, score])

    clf = SimpleNamespace(clean=clean_text, tokenizer=Tokenizer(), max_len=10,
                          predict_proba_encoded=predict)
    drops = failure.deletion_drops(clf, "a b c d e f g h", np.random.default_rng(42))
    assert [len(batch) for batch in calls] == [9, 2]
    assert ((calls[-1] == 0).sum(dim=1) == 5).all()
    assert drops[0] == pytest.approx((5 + 6 + 7 + 8 + 9) / 55)
    assert drops[0] > drops[1]
