"""Offline Streamlit interaction tests and an optional real-artifact smoke test."""

import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from mal.app import components, streamlit_app as app
from mal.app.texts import DEFAULT_ZH_NAMES, TAB_NAMES, format_label
from mal.inference import api, arxiv_api

LABELS = list(DEFAULT_ZH_NAMES)


def model(kind, seed=7):
    run = f"{kind}_keep_s{seed}_20261228-173713"
    meta = dict(
        run_id=run, model_type=kind, text_variant="keep", seed=seed,
        labels=LABELS, thresholds=dict.fromkeys(LABELS, 0.5), val_metrics={"macro_ap": 0.9264},
    )
    return dict(run_id=run, run_dir=Path(run), meta=meta, is_rep=True)


def start(timeout=10):
    # Import the module inside the script thread so patched resource loaders are used.
    at = AppTest.from_string("from mal.app.streamlit_app import main\nmain()", default_timeout=timeout)
    at.run()
    assert not at.exception
    return at


def select(at, label, value):
    next(box for box in at.selectbox if box.label == label).select(value).run()
    assert not at.exception and not at.error


@pytest.fixture
def offline(monkeypatch, tmp_path):
    calls = Counter()
    models = [model("scibert"), model("textcnn")]
    # No release files required. Exercise the actual map with one synthetic point.
    (tmp_path / "topic_map_sample.csv").write_text(
        "arxiv_id,title,year,primary,pc1,pc2\n2101.01000,Paper,2021,math.AG,0,1\n"
    )
    monkeypatch.setattr(app, "resolve_project_path", lambda path: tmp_path / Path(path).name)
    monkeypatch.setattr(app, "_discover_models", lambda: models)

    def predict(texts):
        calls["predict"] += 1
        return [[0.4, 0.6] + [0.1] * 10]

    def classifier(run, device):
        meta = next(m["meta"] for m in models if m["run_id"] == run)
        return SimpleNamespace(meta=meta, labels=LABELS, predict_proba=predict,
                               clean=lambda text: SimpleNamespace(text=text))

    def explain(clf, text, target):
        calls["explain"] += 1
        return [
            dict(start=i, end=i + 1, token=text[i], weight=i - 1, label=LABELS[target])
            for i in range(min(14, len(text)))
        ]

    class Index:
        def __init__(self, name):
            self.index_id = name
            self.clf = self

        def embed(self, texts):
            calls["embed"] += 1
            return (1, 2)

        def project_2d(self, vec):
            calls["project"] += 1
            return vec

        def query_vector(self, vec, top_k, exclude_arxiv_id):
            calls["retrieve"] += 1
            if exclude_arxiv_id:
                calls[exclude_arxiv_id] += 1
            return [dict(arxiv_id=f"2301.0000{i}", title="Test", score=0.8) for i in range(top_k)]

    monkeypatch.setattr(app, "_cached_classifier", classifier)
    monkeypatch.setattr(api, "_run_explainer", explain)
    monkeypatch.setattr(app, "_find_index_options", lambda _: {"A": (Path("A"), ""), "B": (Path("B"), "")})
    monkeypatch.setattr(app, "_cached_index", lambda path, run, device: Index(path))
    return calls


def test_model_labels():
    models = [model("scibert"), model("textcnn"), model("tfidf_lr", 42)]
    labels = app._model_labels(models)
    assert labels == [
        "★ SciBERT (keep · s7) · AP 0.926",
        "★ TextCNN (keep · s7) · AP 0.926",
        "★ TF-IDF+LR (keep · s42) · AP 0.926",
    ]
    more = app._model_labels(models + [dict(models[0], run_id="other")])
    assert more[1:3] == labels[1:] and len(set(more)) == 4
    assert all("20261228" not in name for name in more)


def test_no_models(monkeypatch):
    monkeypatch.setattr(app, "_discover_models", lambda: [])
    at = start()
    assert "download_release.py" in at.error[0].value
    assert "LLM" in at.info[0].value


def test_chart_shared_thresholds(monkeypatch):
    render = Mock()
    monkeypatch.setattr(components.st, "altair_chart", render)
    scores = {label: i / 12 for i, label in enumerate(LABELS)}
    thresholds = {label: 0.25 + i / 100 for i, label in enumerate(LABELS)}
    components.render_score_chart(dict(scores=scores, thresholds_used=thresholds, predicted=[]))
    chart = render.call_args.args[0]
    assert list(chart.data["label"]) == LABELS[::-1]
    assert list(chart.data["threshold"]) == list(thresholds.values())[::-1]
    spec = chart.to_dict()
    bar, tick = spec["layer"]
    assert tick["mark"]["orient"] == "vertical"
    assert tick["encoding"]["y"] == bar["encoding"]["y"]
    assert bar["encoding"]["y"]["axis"]["labelOverlap"] is False
    assert len(bar["encoding"]["y"]["sort"]) == 12
    assert tick["encoding"]["x"]["field"] == "threshold"
    assert tick["encoding"]["x"]["axis"] == bar["encoding"]["x"]["axis"] is not None
    assert spec["resolve"]["scale"] == {"x": "shared", "y": "shared"}


def test_sample_cache_and_stale_input(offline):
    at = start()
    assert [tab.label for tab in at.tabs] == TAB_NAMES and not at.error
    at.button[0].click().run()
    assert "请输入" in at.error[0].value and not offline
    at.radio[0].set_value("内置演示样例").run()
    at.button[0].click().run()
    assert not at.exception and at.success and "math.AP" in at.success[0].value
    assert offline == dict.fromkeys(["predict", "explain", "embed", "project", "retrieve"], 1)
    assert "★ 当前查询" in at.tabs[2].caption[0].value
    before = offline.copy()
    at.slider[0].set_value(-0.2).run()
    assert "math.AG" in at.success[0].value
    at.slider[0].set_value(0.2).run()
    assert not at.success and "最接近" in at.warning[0].value
    assert offline == before and "★ 当前查询" in at.tabs[2].caption[0].value

    select(at, "归因解释目标学科", format_label("math.AG"))
    assert offline - before == {"explain": 1}
    select(at, "返回相似论文条数", 3)
    assert sum("余弦相似度" in m.value for m in at.markdown) == 3
    assert offline["embed"] == offline["project"] == 1
    select(at, "相似检索模式", "B")
    assert (offline["predict"], offline["explain"], offline["retrieve"]) == (1, 2, 3)
    select(at, "选择本地模型", 1)
    assert (offline["predict"], offline["explain"], offline["retrieve"]) == (2, 3, 3)
    select(at, "相似检索模式", "不检索")
    assert "★ 当前查询" not in at.tabs[2].caption[0].value
    select(at, "选择内置样例", 1)
    assert "last_query" not in at.session_state and not at.get("html")
    at.button[0].click().run()
    assert offline["predict"] == 3
    at.radio[0].set_value("粘贴标题 + 摘要").run()
    assert "last_query" not in at.session_state and not at.get("html")


def test_short_non_english_and_xss(offline):
    at = start()
    at.text_area[0].input("数学论文标题和摘要中的偏微分方程 <script>alert(1)</script> $x^2$")
    at.button[0].click().run()
    assert not at.exception and at.success
    assert any("较短" in w.value for w in at.warning)
    assert any("非英文" in w.value for w in at.warning)
    html = at.get("html")[0].proto.body
    assert "<mark " in html and "&lt;script&gt;" in html and "<script>" not in html
    assert at.tabs[0].dataframe[0].value["归因权重"].tolist() == list(range(12, 2, -1))
    preview = next(e for e in at.expander if "LaTeX" in e.label).markdown[0]
    assert "$x^2$" in preview.value and "<script>" not in preview.value and not preview.proto.allow_html
    at.text_area[0].input("changed").run()
    assert "last_query" not in at.session_state and not at.get("html")


def test_arxiv_validation_fetch_and_exclusion(offline, monkeypatch):
    at = start()
    at.radio[0].set_value("arXiv 编号 / 链接").run()
    at.text_input[0].input("bad-id")
    at.button[0].click().run()
    assert "2401.12345" in at.error[0].value and not offline
    fetch = Mock(side_effect=[arxiv_api.ArxivFetchError("超时"), dict(
        arxiv_id="2101.12345", source="local_db", title="Title", abstract="Abstract",
        known_paper=dict(primary="math.AG", labels=["math.AG"], split="train"),
    )])
    monkeypatch.setattr(app, "fetch_arxiv", fetch)
    at.text_input[0].input("2101.12345")
    at.button[0].click().run()
    assert "粘贴" in at.warning[0].value and "last_query" not in at.session_state
    at.button[0].click().run()
    assert any("训练集" in w.value for w in at.warning)
    at.slider[0].set_value(0.05).run()
    assert at.success and fetch.call_count == 2 and offline["2101.12345"] == 1
    at.radio[0].set_value("内置演示样例").run()
    assert "last_query" not in at.session_state and "★ 当前查询" not in at.tabs[2].caption[0].value


def test_missing_resources_and_gpu_retry(offline, monkeypatch):
    load = app._cached_classifier

    def oom(run, device):
        clf = load(run, device)
        if device != "cpu":
            clf.predict_proba = Mock(side_effect=RuntimeError("CUDA out of memory"))
        return clf

    monkeypatch.setattr(app, "_cached_classifier", oom)
    monkeypatch.setattr(app, "_cached_index", Mock(side_effect=FileNotFoundError("index")))
    at = start()
    at.text_area[0].input("Partial differential equations")
    at.button[0].click().run()
    assert at.success and not at.exception and offline["predict"] == 1
    assert any("CPU" in w.value for w in at.warning)
    assert any("download_release.py" in w.value for w in at.warning)
    monkeypatch.setattr(app, "_cached_classifier", Mock(side_effect=FileNotFoundError("weights")))
    at.run()
    assert not at.exception and "download_release.py" in at.error[0].value


@pytest.mark.data
def test_real_app_startup(monkeypatch):
    # A worktree can use a read-only release directory without copying large weights.
    if root := os.getenv("MAL_TEST_OUTPUTS"):
        resolve = app.resolve_project_path

        def paths(path):
            if path in ("outputs/models", "outputs/index"):
                return Path(root) / Path(path).name
            return resolve(path)

        monkeypatch.setattr(app, "resolve_project_path", paths)
    if not app._discover_models():
        pytest.skip("No local model runs")
    at = start(timeout=90)
    assert not at.error and [tab.label for tab in at.tabs] == TAB_NAMES
    for name in ["experiments_summary_agg.csv", "latex_ablation_paired.csv"]:
        path = app.resolve_project_path(f"outputs/summary/{name}")
        if path.exists():
            expected = pd.read_csv(path)
            actual = next(df.value for df in at.tabs[1].dataframe if list(df.value) == list(expected))
            pd.testing.assert_frame_equal(actual, expected)
