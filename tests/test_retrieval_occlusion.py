"""G0 retrieval and fixed-sequence attribution tests using only local CPU models."""

from __future__ import annotations

import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import BertPreTokenizer
from tokenizers.processors import BertProcessing
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

from mal.data.tokenize import tokenize
from mal.explain import occlusion
from mal.models.scibert import SciBertClassifier, SciBertMultiLabel
from mal.models.textcnn import TextCnnClassifier, TextCnnNet, build_vocab
from mal.models.tfidf_lr import TfidfLrClassifier
from mal.retrieval.eval import (
    evaluate_retrieval_method, evaluate_six_baselines, export_retrieval_spotcheck,
)
from mal.retrieval.index import SciBertPcaIndex, TfidfSparseIndex, load_retrieval_index
from mal.retrieval.search import cosine_search

LABELS = ["math.AG", "math.AP", "math.CO"]
FORMULA = r"$\mathcal{O}_X$"


def papers(n=10, test=False):
    return pd.DataFrame([
        {
            "arxiv_id": f"{2024 if test else 2022}.{i:05d}", "title": f"graph {i}",
            "abstract": "ring theory", "year": 2024 if test else 2022,
            "split": "test" if test else ("val" if i % 4 == 0 else "train"),
            "primary": LABELS[i % 3], "labels": np.array([LABELS[i % 3], LABELS[(i + 1) % 3]]),
        }
        for i in range(n)
    ], index=np.arange(10, 10 + n))


@pytest.mark.parametrize("kind", [SciBertPcaIndex, TfidfSparseIndex])
def test_index_roundtrip_and_exclusion(kind, tmp_path):
    df = papers()
    rng = np.random.default_rng(43)
    train = (df.split == "train").to_numpy()
    vectors = rng.random((len(df), 12), dtype=np.float32)
    if kind is SciBertPcaIndex:
        index = kind().fit(vectors, df, train_df=df.loc[train])
        assert index.vectors_fp16.dtype == np.float16
        assert index.pca_components.shape == (train.sum(), 12)
        np.testing.assert_allclose(index.pca_mean, vectors[train].mean(axis=0))
        np.testing.assert_allclose(index.project_2d(vectors[2]), index.coords_2d[2], atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(index.vectors.astype(float), axis=1), 1, atol=5e-4)
        with pytest.raises(ValueError, match="train"):
            kind().fit(vectors, df, train_mask=np.ones(len(df), dtype=bool))
    else:
        vectors[vectors < .4] = 0
        vectors = csr_matrix(vectors)
        index = kind().fit(vectors, df)
        assert isinstance(index.vectors, csr_matrix) and index.vectors.dtype == np.float32
        assert index.vectors.shape == vectors.shape
        np.testing.assert_allclose(np.linalg.norm(index.vectors.toarray(), axis=1), 1, atol=1e-6)

    aid = df.arxiv_id.iloc[2]
    hits = index.query_vector(vectors[2], top_k=len(df))
    assert hits[0] == {
        "arxiv_id": aid, "title": "graph 2", "score": pytest.approx(1, abs=1e-5),
        "labels": df.labels.iloc[2].tolist(), "year": 2022,
        "url": f"https://arxiv.org/abs/{aid}", "split": "train",
    }
    assert all(a["score"] > b["score"] for a, b in zip(hits, hits[1:]))
    assert index.query_vector(vectors[2], 99, aid) == hits[1:]
    assert index.query_vector(vectors[2], 0) == []
    json.dumps(hits, allow_nan=False)

    path = index.save(tmp_path)
    assert path.name == f"index_{index.index_id}.npz"
    with np.load(path, allow_pickle=False) as arrays:
        assert {"arxiv_ids", "titles", "years", "splits", "primaries", "labels_json"} <= set(arrays)
        assert all(not arrays[key].dtype.hasobject for key in arrays)
    clf = Mock()
    clf.embed.return_value = vectors[2:3]
    restored = load_retrieval_index(path, clf=clf)
    assert isinstance(restored, kind)
    assert restored.query_vector(vectors[2], 10) == hits
    assert restored.query_text("graph", 3, aid) == hits[1:4]
    clf.embed.assert_called_once_with(["graph"])
    if kind is SciBertPcaIndex:
        assert restored.project_2d(vectors[2]) == index.project_2d(vectors[2])
        np.testing.assert_array_equal(restored.coords_2d, index.coords_2d)
    with pytest.raises(ValueError, match="bind_classifier"):
        kind.load(path).query_text("graph")
    with pytest.raises(ValueError, match="train"):
        kind().fit(vectors, papers(test=True))


@pytest.mark.parametrize("dtype", [np.float16, np.float32, csr_matrix])
def test_cosine_ties_zeros_and_negative_scores(dtype):
    lib = dtype([[0, 0], [0, 3], [-4, 0], [2, 1]])
    query = dtype([[3, 0]])
    hits = cosine_search(lib, query, papers(4), top_k=4)
    assert [h["score"] for h in hits] == pytest.approx([2 / np.sqrt(5), 0, 0, -1])
    assert cosine_search(lib, query, papers(4), top_k=2) == hits[:2]
    assert hits[1]["title"] == "graph 0"
    zeros = cosine_search(lib, dtype([[0, 0]]), papers(4), top_k=2)
    assert [(h["title"], h["score"]) for h in zeros] == [("graph 0", 0), ("graph 1", 0)]


def test_precision_and_random():
    lib = np.array([[5, 0], [4, 1], [3, 2], [2, 3], [1, 4], [0, 5]])
    queries = np.eye(2)
    labels = [["a"], ["b", "a"], ["c"], ["a"], ["c"], ["b"]]
    args = (labels, [["a"], ["b"]], list("abcacb"), ["a", "b"])
    # First five share a 3 times, last five share b twice. Each has 2 primary hits.
    scores = evaluate_retrieval_method("hand", lib, queries, *args)
    assert scores["label_p_at_k"] == .5
    assert scores["primary_p_at_k"] == .4
    random = evaluate_retrieval_method("Random", None, None, *args, is_random=True, seed=9)
    assert random == evaluate_retrieval_method("Random", None, None, *args, is_random=True, seed=9)
    assert 0 <= random["primary_p_at_k"] <= random["label_p_at_k"] <= 1
    all_hits = evaluate_retrieval_method("Random", None, None, *args, k=8, is_random=True)
    assert all_hits["label_p_at_k"] == pytest.approx(5 / 12)


def test_six_baselines_train_only_svd(monkeypatch):
    lib, queries = papers(), papers(4, test=True)
    rng = np.random.default_rng(8)
    x = rng.random((14, 12), dtype=np.float32)
    tfidf = csr_matrix(x)
    original = TruncatedSVD.fit
    seen = []

    def record_fit(self, features):
        seen.append(features.toarray())
        return original(self, features)

    monkeypatch.setattr(TruncatedSVD, "fit", record_fit)
    rows = evaluate_six_baselines(
        lib, queries, tfidf[:10], tfidf[10:], x[:10], x[10:], x[:10], x[10:],
    )
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], x[:10][lib.split == "train"])
    assert [row["name"] for row in rows] == [
        "Random", "Sparse TF-IDF", "TF-IDF + SVD(256)", "TextCNN",
        "SciBERT (768d)", "SciBERT + PCA(256, fp16)",
    ]
    for row in rows:
        assert 0 <= row["primary_p_at_k"] <= row["label_p_at_k"] <= 1


def test_stratified_spotcheck(tmp_path):
    lib = papers()
    texts = lib.title.tolist()
    y = np.array([[int(c in labels) for c in LABELS] for labels in lib.labels])
    clf = TfidfLrClassifier(LABELS).fit(texts, y)
    index = TfidfSparseIndex().fit(clf.embed(texts), lib).bind_classifier(clf)
    queries = pd.concat([lib, papers(30, test=True)], ignore_index=True)
    path = tmp_path / "spotcheck.json"
    records = export_retrieval_spotcheck(index, queries, path)
    assert json.loads(path.read_text(encoding="utf-8")) == records
    assert records == export_retrieval_spotcheck(index, queries.iloc[::-1], path)
    assert len({r["arxiv_id"] for r in records}) == len(records) == 20
    assert {r["primary"] for r in records} == set(LABELS)
    for row in records:
        assert row["arxiv_id"].startswith("2024.") and len(row["retrieved"]) == 5
        for hit in row["retrieved"]:
            assert hit["label_match"] == bool(set(row["labels"]) & set(hit["labels"]))
            assert hit["primary_match"] == (row["primary"] == hit["primary"])


def tiny_scibert(variant, max_len):
    tokens = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "graph", "##s", "ring", "tail", "x",
    ]
    backend = Tokenizer(WordPiece(vocab={t: i for i, t in enumerate(tokens)}, unk_token="[UNK]"))
    backend.pre_tokenizer = BertPreTokenizer()
    backend.post_processor = BertProcessing(("[SEP]", 3), ("[CLS]", 2))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]", mask_token="[MASK]",
        cls_token="[CLS]", sep_token="[SEP]",
    )
    tokenizer.add_special_tokens({"additional_special_tokens": ["[MATH]"]})
    backbone = BertModel(BertConfig(
        vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=2,
        num_attention_heads=4, intermediate_size=64,
    ))
    return SciBertClassifier(
        SciBertMultiLabel(backbone, len(LABELS)), tokenizer, LABELS, variant,
        max_len=max_len, device="cpu",
    )


def tiny_cnn(variant, max_len):
    vocab = build_vocab([tokenize(f"graphs ring tail [MATH] {FORMULA} x y")], min_count=1)
    model = TextCnnNet(len(vocab), len(LABELS), embed_dim=8, num_filters=4)
    return TextCnnClassifier(model, vocab, LABELS, variant, max_len=max_len, device="cpu")


@pytest.mark.parametrize("factory", [tiny_scibert, tiny_cnn])
@pytest.mark.parametrize("variant", ["keep", "strip"])
def test_fixed_sequence_and_raw_intervals(factory, variant, monkeypatch):
    raw = "  graphs \n " + FORMULA + " ring " + "tail " * 50
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(4)
        clf = factory(variant, 16)
    clean = clf.clean(raw)
    original = clf._tokenize([clean.text])
    bert = factory is tiny_scibert
    if bert:
        tokenizer = clf.tokenizer
        encode = Mock(wraps=tokenizer)
        encode.mask_token_id = tokenizer.mask_token_id
        monkeypatch.setattr(clf, "tokenizer", encode)
        offsets = tokenizer(
            clean.text, return_offsets_mapping=True, truncation=True, max_length=16,
        )["offset_mapping"]
        boundary = max(e for s, e in offsets)
    else:
        encode = Mock(wraps=occlusion.tokenize_with_spans)
        monkeypatch.setattr(occlusion, "tokenize_with_spans", encode)
        boundary = occlusion.tokenize_with_spans(clean.text)[15][2]
        encode.reset_mock()
    monkeypatch.setattr(clf, "clean", Mock(wraps=clf.clean))
    captured = []

    def capture(model, args, output):
        captured.append((args, output.sigmoid()[:, 1]))

    hook = clf.model.register_forward_hook(capture)
    try:
        hits = occlusion.explain_occlusion(clf, raw, 1, batch_size=3)
    finally:
        hook.remove()
    clf.clean.assert_called_once_with(raw)
    encode.assert_called_once()
    assert len(captured) > 1
    assert all(ids.shape[1] == clf.max_len and len(ids) <= 3 for (ids, *_), _ in captured)
    rows = torch.cat([args[0] for args, _ in captured])
    scores = torch.cat([scores for _, scores in captured])
    assert torch.equal(rows[:1], original[0])
    assert len(rows) == len(hits) + 1
    changed = rows[1:] != rows[0]
    assert (changed.sum(dim=0) <= 1).all()
    assert (rows[1:][changed] == (tokenizer.mask_token_id if bert else 1)).all()
    if bert:
        masks = torch.cat([args[1] for args, _ in captured])
        assert torch.equal(masks, original[1].expand_as(rows))
        assert not changed[:, [0, -1]].any()
        assert changed[:, 1:-1].sum(dim=0).eq(1).all()
        assert changed[0].sum() == 2  # graph + ##s
    else:
        assert changed.sum(dim=0).eq(1).all()
    formula_tokens = 9 if bert else len(tokenize(FORMULA))
    assert changed[1].sum() == (1 if variant == "strip" else formula_tokens)
    assert [h["token"] for h in hits[:3]] == ["graphs", FORMULA, "ring"]
    assert hits[-1]["end"] == clean.span_map[boundary - 1][1] < len(raw)
    previous = 0
    for i, hit in enumerate(hits):
        assert set(hit) == {"start", "end", "token", "label", "weight"}
        assert previous <= hit["start"] < hit["end"] <= len(raw)
        assert raw[hit["start"]:hit["end"]] == hit["token"]
        assert hit["label"] == LABELS[1]
        assert hit["weight"] == pytest.approx(float(scores[0] - scores[i + 1]))
        previous = hit["end"]


@pytest.mark.parametrize("factory", [tiny_scibert, tiny_cnn])
def test_math_spaces_even_merging_and_top_k(factory):
    clf = factory("keep", 32)
    explain = occlusion.explain_occlusion
    raw = "ring $x + y$ ring"
    assert [h["token"] for h in explain(clf, raw, 0)] == ["ring", "$x + y$", "ring"]
    many = " ".join(["ring"] * 11)
    merged = explain(clf, many, 0, max_units=4)
    assert sorted(len(h["token"].split()) for h in merged) == [2, 3, 3, 3]
    top = explain(clf, many, 0, max_units=4, top_k=2)
    assert top == sorted(sorted(merged, key=lambda h: -abs(h["weight"]))[:2], key=lambda h: h["start"])
    assert explain(clf, "  ", 0) == []


@pytest.mark.parametrize("factory,max_len", [(tiny_scibert, 5), (tiny_cnn, 2)])
def test_truncation_inside_formula(factory, max_len):
    clf = factory("keep", max_len)
    raw = "ring $x + y + x$ tail"
    hits = occlusion.explain_occlusion(clf, raw, 0)
    assert [hit["token"] for hit in hits] == ["ring", "$x"]
    assert hits[-1]["end"] == raw.index("x") + 1


@pytest.mark.parametrize("factory", [tiny_scibert, tiny_cnn])
def test_formula_adjacent_to_punctuation(factory):
    clf = factory("strip", 16)
    raw = f"graphs &amp; ring{FORMULA}, tail"
    hits = occlusion.explain_occlusion(clf, raw, 1)
    formula, = [hit for hit in hits if hit["token"] == FORMULA]
    assert formula["start"] == raw.index("$") and formula["end"] == raw.index(",")
