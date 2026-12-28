"""Inspect frozen classification errors, retrieval candidates and attribution fidelity."""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from mal.config import project_root
from mal.data.build_dataset import load_dataset, make_multihot_matrix, make_primary_indices
from mal.data.clean import combine_title_abstract
from mal.evaluation.metrics import compute_metrics
from mal.utils import read_json, write_json

if __package__:
    from .export_demo_samples import scibert_predictions
else:
    from export_demo_samples import scibert_predictions


def confusion_analysis(test, labels, scores):
    """Rates use all Test papers with the source primary as denominator."""
    primary = make_primary_indices(test, labels)
    top = scores.argmax(axis=1)
    groups = defaultdict(list)
    for i in np.flatnonzero(top != primary):
        groups[labels[primary[i]], labels[top[i]]].append(i)
    pairs = sorted(groups, key=lambda key: (-len(groups[key]), key))
    support = Counter(test.primary)
    summary = [
        {"true_primary": src, "pred_top1": dst, "count": len(groups[src, dst]),
         "support": support[src], "rate": len(groups[src, dst]) / support[src]}
        for src, dst in pairs[:10]
    ]
    # Prefer confident errors outside the true label set, one per pair per round.
    examples = []
    for src, dst in pairs:
        for rank, i in enumerate(sorted(groups[src, dst], key=lambda i: (
            dst in test.labels.iat[i], -scores[i, top[i]], test.arxiv_id.iat[i]
        ))):
            examples.append((rank, i))
    selected = []
    for _, i in sorted(examples, key=lambda item: item[0])[:12]:
        row = test.iloc[i]
        selected.append({
            "arxiv_id": row.arxiv_id, "title": row.title, "true_primary": row.primary,
            "true_labels": list(row.labels), "pred_top1": labels[top[i]],
            "pred_score": scores[i, top[i]], "true_score": scores[i, primary[i]],
        })
    return summary, selected


def formula_sensitive(test, labels, variants):
    idx = (np.arange(len(test)), make_primary_indices(test, labels))
    keep, strip = variants["keep"][idx], variants["strip"][idx]
    delta = keep - strip
    order = sorted(range(len(test)), key=lambda i: (-abs(delta[i]), test.arxiv_id.iat[i]))
    selected = order[:10]
    # Maximize absolute change subject to representing both directions when possible.
    for sign in (1, -1):
        if not any(sign * delta[i] > 0 for i in selected):
            other = next((i for i in order if sign * delta[i] > 0), None)
            if other is not None:
                selected[-1] = other
    return [
        {"arxiv_id": test.arxiv_id.iat[i], "title": test.title.iat[i],
         "primary": test.primary.iat[i], "latex_count": test.latex_count.iat[i],
         "keep_score": keep[i], "strip_score": strip[i], "delta": delta[i]}
        for i in selected
    ]


def retrieval_offtopic(records):
    """Flag candidates for human review. Lexical overlap alone cannot establish relevance."""
    def terms(title):
        return set(re.findall(r"[a-z]{3,}", title.lower())) - ENGLISH_STOP_WORDS

    result = {"n_queries": len(records), "title_jaccard_cutoff": .1}
    for model, key in (("scibert", "retrieved"), ("tfidf", "retrieved_tfidf")):
        counts = Counter()
        examples = []
        for query in records:
            words = terms(query["title"])
            for rank, hit in enumerate(query[key], 1):
                counts["n_hits"] += 1
                others = terms(hit["title"])
                overlap = len(words & others) / max(1, len(words | others))
                if not hit["primary_match"]:
                    reason = "cross_class"
                elif overlap <= result["title_jaccard_cutoff"]:
                    reason = "same_class_low_overlap"
                else:
                    continue
                counts[reason] += 1
                examples.append({
                    "reason": reason, "query_id": query["arxiv_id"], "query_title": query["title"],
                    "query_primary": query["primary"], "rank": rank, "arxiv_id": hit["arxiv_id"],
                    "title": hit["title"], "primary": hit["primary"], "score": hit["score"],
                    "label_match": hit["label_match"], "title_jaccard": overlap,
                })
        result[model] = {
            "n_hits": counts["n_hits"], "cross_class": counts["cross_class"],
            "same_class_low_overlap": counts["same_class_low_overlap"],
            "review_candidates": sorted(examples, key=lambda e: (e["rank"], e["title_jaccard"])),
        }
    return result


def author_overlap(train, test, meta, scores):
    authors = {name for names in train.authors_parsed for name in names if name}
    shared = np.array([not authors.isdisjoint(names) for names in test.authors_parsed])
    targets = make_multihot_matrix(test, meta["labels"])
    result = {"fraction": shared.mean()}
    for key, mask in (("overlap", shared), ("no_overlap", ~shared)):
        metrics = compute_metrics(
            targets[mask], scores[mask], meta["thresholds"], meta["labels"]
        ) if mask.any() else {}
        result[key] = {"n": mask.sum(), "macro_ap": metrics.get("macro_ap"),
                       "macro_f1": metrics.get("macro_f1")}
    return result


def deletion_drops(clf, text, rng):
    """Jointly mask five units on the original token sequence for both interventions."""
    from mal.explain.occlusion import _units

    clean = clf.clean(text)
    encoded = clf.tokenizer(
        clean.text, return_offsets_mapping=True, truncation=True, max_length=clf.max_len,
        return_tensors="pt", return_token_type_ids=False,
    )
    ids, attention = encoded["input_ids"], encoded["attention_mask"]
    offsets = encoded["offset_mapping"][0].tolist()
    units = _units(clean, offsets, max(e for _, e in offsets), True, 160)
    if len(units) < 5:
        return None
    mask = clf.tokenizer.mask_token_id
    if mask is None:
        raise ValueError("SciBERT occlusion requires a mask token")
    batch = ids.expand(1 + len(units), -1).clone()
    for i, unit in enumerate(units, 1):
        batch[i, unit.positions] = mask
    scores = clf.predict_proba_encoded(batch, attention.expand_as(batch))
    label = scores[0].argmax()
    weights = scores[0, label] - scores[1:, label]
    if np.count_nonzero(weights > 0) < 5:
        return None
    top = np.argsort(-weights, kind="stable")[:5]
    random = rng.choice(len(units), 5, replace=False)
    deleted = ids.expand(2, -1).clone()
    for row, indices in enumerate((top, random)):
        for i in indices:
            deleted[row, units[i].positions] = mask
    after = clf.predict_proba_encoded(deleted, attention.expand_as(deleted))
    return scores[0, label] - after[:, label]


def faithfulness(clf, test, n):
    rng = np.random.default_rng(2026)
    drops = []
    papers = test.sort_values("arxiv_id").sample(frac=1, random_state=2026)
    for row in papers.itertuples(index=False):
        change = deletion_drops(clf, combine_title_abstract(row.title, row.abstract), rng)
        if change is not None:
            drops.append(change)
        if len(drops) == n:
            break
    top, random = np.mean(drops, axis=0) if drops else (None, None)
    return {"target": "top1_fallback", "n_requested": n, "n": len(drops),
            "top5_mean_drop": top, "random5_mean_drop": random}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faithfulness-n", type=int, help="Default 50 on CUDA, 0 on CPU")
    parser.add_argument("--skip-author-overlap", action="store_true")
    args = parser.parse_args()
    n = args.faithfulness_n
    if n is None:
        import torch
        n = 50 if torch.cuda.is_available() else 0
    if n < 0:
        parser.error("--faithfulness-n must be nonnegative")

    outputs = project_root() / "outputs"
    summary = outputs / "summary"
    df = load_dataset()
    test = df.loc[df.split == "test"].reset_index(drop=True)
    meta, variants = scibert_predictions(outputs, test)
    if set(variants) != {"keep", "strip"}:
        raise FileNotFoundError(f"Missing matched SciBERT predictions for seed {meta['seed']}")
    scores = variants[meta["text_variant"]]
    pairs, examples = confusion_analysis(test, meta["labels"], scores)
    report = {
        "run_id": meta["run_id"], "top_confused_pairs": pairs, "confused_pairs": examples,
        "formula_sensitive": formula_sensitive(test, meta["labels"], variants),
        "retrieval_offtopic": retrieval_offtopic(read_json(summary / "retrieval_spotcheck_20.json")),
    }
    if not args.skip_author_overlap and "authors_parsed" in df:
        report["author_overlap"] = author_overlap(df.loc[df.split == "train"], test, meta, scores)
    if n:
        from mal.models.loader import load_classifier

        clf = load_classifier(outputs / "models" / meta["run_id"])
        report["faithfulness"] = faithfulness(clf, test, n)
    print(write_json(summary / "failure_analysis.json", report))


if __name__ == "__main__":
    main()
