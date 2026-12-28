"""Offline G0 model tests using tiny deterministic CPU models."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from safetensors.torch import load_file
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import BertProcessing
from transformers import AutoModel, BertConfig, PreTrainedTokenizerFast

from mal.data.tokenize import tokenize
from mal.models.loader import load_classifier
from mal.models.scibert import SciBertClassifier, SciBertMultiLabel
from mal.models.textcnn import (
    PAD_TOKEN, UNK_TOKEN, TextCnnClassifier, TextCnnNet, build_vocab, encode_tokens,
)
from mal.models.tfidf_lr import TfidfLrClassifier
from mal.utils import read_json, write_json

LABELS = ["math.AG", "math.AP", "math.CO"]
TEXTS = ["graph $x$", "ring", "group theory graph", r"group \Delta"]


def metadata():
    return {
        "seed": np.int64(42), "val_metrics": {"macro_ap": np.float32(0.75)},
        "thresholds": {label: np.float32(0.5) for label in LABELS},
    }


@pytest.fixture(autouse=True)
def fixed_seed():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield


def check_meta(clf, run_dir):
    meta = read_json(run_dir / "meta.json")
    assert json.loads(json.dumps(clf.meta, allow_nan=False)) == meta
    assert meta["format_version"] == "1.1"
    assert meta["model_type"] == clf.model_type
    assert meta["labels"] == LABELS and meta["text_variant"] == clf.text_variant
    assert meta["params_m"] > 0 and meta["weights_mb"] > 0
    assert type(clf.meta["seed"]) is int
    assert type(clf.meta["val_metrics"]["macro_ap"]) is float
    assert clf.meta["thresholds"] == dict.fromkeys(LABELS, 0.5)


def check_outputs(clf, texts, dim):
    probs, features = clf.predict_proba(texts), clf.embed(texts)
    assert probs.shape == (len(texts), len(LABELS))
    assert probs.dtype == features.dtype == np.float32
    assert ((0 <= probs) & (probs <= 1)).all()
    assert features.shape == (len(texts), dim)
    dense = features.toarray() if isinstance(features, csr_matrix) else features
    np.testing.assert_allclose(np.linalg.norm(dense, axis=1), 1, atol=1e-6)
    assert clf.predict_proba([]).shape == (0, len(LABELS))
    assert clf.embed([]).shape == (0, dim)
    return probs, dense


@pytest.mark.parametrize("variant", ["keep", "strip"])
def test_tfidf_pipeline(tmp_path, variant):
    texts = [r"graph $\Delta$", r"ring $\delta$", "group [MATH]", "graph ring"]
    y = np.array([[0, 1, 1], [1, 0, 0], [0, 1, 0], [1, 0, 1]])
    clf = TfidfLrClassifier(
        LABELS, variant, vectorizer_kwargs={"lowercase": True, "ngram_range": [1, 2]},
        classifier_kwargs={"random_state": 42}, meta=metadata(),
    ).fit(texts, y)
    vec = clf.vectorizer
    assert vec.lowercase is False and vec.tokenizer is tokenize and vec.token_pattern is None
    assert vec.norm == "l2"
    assert clf.classifier.estimator.solver == "liblinear"
    assert clf.classifier.estimator.class_weight == "balanced"
    assert "[MATH]" in vec.vocabulary_
    if variant == "keep":
        assert {r"\Delta", r"\delta"} <= vec.vocabulary_.keys()
    else:
        assert not {r"\Delta", r"\delta"} & vec.vocabulary_.keys()
    assert isinstance(clf.embed(texts), csr_matrix)
    probs, features = check_outputs(clf, texts, len(vec.vocabulary_))
    clf.save(tmp_path)
    check_meta(clf, tmp_path)
    assert [p.name for p in (tmp_path / "weights").iterdir()] == ["model.joblib"]
    restored = load_classifier(str(tmp_path))
    assert list(restored.pipeline.named_steps) == ["vectorizer", "classifier"]
    assert restored.vectorizer.tokenizer is tokenize
    assert np.max(np.abs(restored.predict_proba(texts) - probs)) < 1e-6
    assert np.max(np.abs(restored.embed(texts).toarray() - features)) < 1e-6
    expected = "graph [MATH]" if variant == "strip" else texts[0]
    assert restored.clean(texts[0]).text == expected
    manual = vec.transform([expected])
    np.testing.assert_allclose(restored.embed(texts[:1]).toarray(), manual.toarray())
    np.testing.assert_allclose(restored.predict_proba(texts[:1]), clf.classifier.predict_proba(manual))


def test_vocab_order_cutoff_and_padding():
    rows = [["z", "a", "z"], ["b", "a", "[MATH]", "b", "b"]]
    vocab = build_vocab(rows, min_count=2)
    assert vocab == {PAD_TOKEN: 0, UNK_TOKEN: 1, "b": 2, "a": 3, "z": 4, "[MATH]": 5}
    assert build_vocab(reversed(rows), min_count=2) == vocab
    assert build_vocab(rows, min_count=2, max_size=4) == {
        PAD_TOKEN: 0, UNK_TOKEN: 1, "b": 2, "[MATH]": 3,
    }
    assert encode_tokens(["z", "unknown"], vocab, 3) == [4, 1, 0]
    assert encode_tokens(["z", "a"], vocab, 1) == [4]


def test_textcnn_short_sequences_and_reload(tmp_path):
    vocab = build_vocab([["graph", "[MATH]", "ring", "group", "theory"]], min_count=1)
    model = TextCnnNet(len(vocab), len(LABELS), embed_dim=12, num_filters=8, dropout=0.3)
    clf = TextCnnClassifier(
        model, vocab, LABELS, "strip", max_len=2, device="cpu", batch_size=2, meta=metadata(),
    )
    clean = ["graph [MATH]", "ring", "group theory graph", "group [MATH]"]
    ids = torch.tensor([encode_tokens(tokenize(t), vocab, 2) for t in clean])
    assert model(ids).shape == (4, 3)
    torch.testing.assert_close(model.encode(ids), model.encode(torch.nn.functional.pad(ids, (0, 3))))
    probs, features = check_outputs(clf, TEXTS, 24)
    np.testing.assert_allclose(clf.predict_proba_ids(ids), probs, atol=1e-6)
    np.testing.assert_allclose(model.embed(ids).detach().numpy(), features, atol=1e-6)
    clf.save(tmp_path)
    check_meta(clf, tmp_path)
    restored = load_classifier(tmp_path, device="cpu")
    assert restored.vocab == vocab and restored.max_len == 2
    assert restored.clean(TEXTS[0]).text == clean[0]
    assert np.max(np.abs(restored.predict_proba(TEXTS) - probs)) < 1e-5
    assert np.max(np.abs(restored.embed(TEXTS) - features)) < 1e-5
    with torch.no_grad():
        for conv in model.convs:
            conv.weight.zero_()
            conv.bias.zero_()
    np.testing.assert_array_equal(clf.embed(TEXTS), np.zeros_like(features))


def tiny_scibert():
    tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "graph", "ring", "group", "theory"]
    tokens.extend(f"word{i}" for i in range(256 - len(tokens)))
    vocab = {token: i for i, token in enumerate(tokens)}
    backend = Tokenizer(WordPiece(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = BertProcessing(("[SEP]", 3), ("[CLS]", 2))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]", mask_token="[MASK]",
        cls_token="[CLS]", sep_token="[SEP]",
    )
    tokenizer.add_special_tokens({"additional_special_tokens": ["[MATH]"]})
    backbone = AutoModel.from_config(BertConfig(
        vocab_size=256, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=4, intermediate_size=64,
    ))
    backbone.resize_token_embeddings(len(tokenizer))
    return SciBertClassifier(
        SciBertMultiLabel(backbone, len(LABELS)), tokenizer, LABELS, text_variant="strip",
        max_len=12, device="cpu", batch_size=2, meta=metadata(),
    )


def test_scibert_masked_mean_and_occlusion():
    clf = tiny_scibert()
    enc = clf.tokenizer(
        ["graph [MATH]", "ring", "group theory graph", "group [MATH]"],
        padding=True, return_tensors="pt",
    )
    ids, mask = enc["input_ids"], enc["attention_mask"]
    assert ids[0, 2] == clf.tokenizer.convert_tokens_to_ids("[MATH]") == 256
    np.testing.assert_allclose(
        clf.predict_proba_encoded(ids, mask, batch_size=1), clf.predict_proba(TEXTS), atol=1e-6,
    )
    ids[0, 1] = clf.tokenizer.mask_token_id
    with torch.no_grad():
        hidden = clf.model.backbone(input_ids=ids, attention_mask=mask).last_hidden_state
        expected = torch.stack([row[m.bool()].mean(0) for row, m in zip(hidden, mask)])
        torch.testing.assert_close(clf.model.encode(ids, mask), expected)
        scores = clf.model.classifier(expected).sigmoid().numpy()
        pooled = clf.model.encode(ids, torch.zeros_like(mask))
        torch.testing.assert_close(pooled, torch.zeros_like(pooled))
    np.testing.assert_allclose(clf.predict_proba_encoded(ids, mask), scores, atol=1e-6)


@pytest.mark.parametrize("fp16", [False, True])
def test_scibert_complete_checkpoint(tmp_path, fp16):
    clf = tiny_scibert()
    probs, features = check_outputs(clf, TEXTS, 32)
    clf.save(tmp_path, fp16=fp16)
    check_meta(clf, tmp_path)
    hf = tmp_path / "weights" / "hf"
    assert read_json(hf / "model_arch.json") == {
        "pooling": "mean", "dropout": 0.1, "num_labels": 3, "hidden_size": 32,
        "dtype": "float16" if fp16 else "float32",
    }
    state = load_file(hf / "model.safetensors")
    assert state.keys() == clf.model.state_dict().keys()
    assert "classifier.weight" in state and any(k.startswith("backbone.") for k in state)
    for key, tensor in clf.model.state_dict().items():
        if tensor.is_floating_point():
            assert tensor.dtype == torch.float32
            assert torch.equal(state[key], tensor.half() if fp16 else tensor)
            assert state[key].dtype == (torch.float16 if fp16 else torch.float32)

    restored = load_classifier(tmp_path, device="cpu")
    assert restored.max_len == 12 and restored.clean(TEXTS[0]).text == "graph [MATH]"
    assert restored.tokenizer.is_fast and "[MATH]" in restored.tokenizer.all_special_tokens
    assert restored.model.classifier.weight.dtype == torch.float32
    actual_p, actual_e = check_outputs(restored, TEXTS, 32)
    p_err = np.max(np.abs(actual_p - probs))
    e_err = np.max(np.abs(actual_e - features))
    print(f"fp16={fp16} vs original: proba={p_err:.8g}, embed={e_err:.8g}")
    assert p_err < (1e-4 if fp16 else 1e-5)
    assert e_err < (1e-3 if fp16 else 1e-5)
    if fp16:
        # Compare at stored precision to isolate reload from lossy weight rounding.
        clf.model.half().float()
        p_delta = np.max(np.abs(actual_p - clf.predict_proba(TEXTS)))
        e_delta = np.max(np.abs(actual_e - clf.embed(TEXTS)))
        print(f"fp16 vs rounded reference: proba={p_delta:.8g}, embed={e_delta:.8g}")
        assert p_delta < 1e-4 and e_delta < 1e-4


def test_scibert_shared_storage_and_vocab_resize(tmp_path):
    clf = tiny_scibert()
    backbone = clf.model.backbone
    # Simulate a tokenizer extended after the backbone was created.
    clf.tokenizer.add_tokens(["newword"])
    clf = SciBertClassifier(clf.model, clf.tokenizer, LABELS, device="cpu")
    assert backbone.get_input_embeddings().num_embeddings == len(clf.tokenizer)
    shared = backbone.get_input_embeddings().weight[:len(LABELS)]
    clf.model.classifier.weight = torch.nn.Parameter(shared)
    clf.model.save_pretrained(tmp_path, clf.tokenizer, fp16=False)
    # A checkpoint can retain the original backbone config after adding tokens.
    config = read_json(tmp_path / "config.json")
    config["vocab_size"] = 256
    write_json(tmp_path / "config.json", config)
    restored, tokenizer = SciBertMultiLabel.from_pretrained(tmp_path)
    assert restored.backbone.get_input_embeddings().num_embeddings == len(tokenizer)
    torch.testing.assert_close(restored.classifier.weight, shared)
    torch.testing.assert_close(
        restored.backbone.get_input_embeddings().weight, backbone.get_input_embeddings().weight,
    )


def test_loader_rejects_unknown_model(tmp_path):
    write_json(tmp_path / "meta.json", {"model_type": "unknown"})
    with pytest.raises(ValueError, match="unknown"):
        load_classifier(tmp_path)
