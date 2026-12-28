"""One-time audited Test evaluation (D8 freeze) + Exp-4 3-layer LaTeX ablation + latency (P1-09)."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from mal.config import project_root, resolve_project_path
from mal.data.build_dataset import (
    load_label_config,
    load_split,
    make_multihot_matrix,
    make_primary_indices,
)
from mal.data.clean import clean_text, combine_title_abstract
from mal.data.tokenize import tokenize
from mal.evaluation.ablation import compute_latex_ablation, save_latex_ablation_outputs
from mal.evaluation.evaluate import (
    evaluate_predictions,
    resolve_test_output_dir,
    write_test_audit,
)
from mal.evaluation.latency import measure_latency
from mal.evaluation.summarize import summarize
from mal.models.loader import load_classifier
from mal.utils import get_git_commit, get_git_tags_at_head, read_json, write_json


def _compute_untruncated_mask(
    model_type: str,
    texts: list[str],
    variant: str,
    max_len: int | None,
    tokenizer=None,
) -> np.ndarray:
    if max_len is None or model_type == "tfidf_lr":
        return np.ones(len(texts), dtype=bool)
    cleaned = [clean_text(t, variant).text for t in texts]
    if model_type == "textcnn":
        return np.asarray([len(tokenize(c)) <= int(max_len) for c in cleaned], dtype=bool)
    if model_type == "scibert":
        assert tokenizer is not None
        out = np.zeros(len(cleaned), dtype=bool)
        for i in range(0, len(cleaned), 512):
            enc = tokenizer(cleaned[i : i + 512], add_special_tokens=True, truncation=False, padding=False)
            for j, ids in enumerate(enc["input_ids"]):
                out[i + j] = len(ids) <= int(max_len)
        return out
    return np.ones(len(texts), dtype=bool)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audited evaluation on sealed Test (or Val dry-run).")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--all-runs", action="store_true", help="Evaluate all non-smoke runs.")
    parser.add_argument("--models-root", default="outputs/models")
    parser.add_argument("--summary-dir", default="outputs/summary")
    parser.add_argument("--force", action="store_true", help="Write forced test run into isolated timestamped dir (never overwrites audit).")
    parser.add_argument("--skip-tag-check", action="store_true", help="Only allowed for --split val dry-runs.")
    args = parser.parse_args()

    split = str(args.split)
    models_root = resolve_project_path(args.models_root)
    summary_dir = resolve_project_path(args.summary_dir)

    git_commit = get_git_commit(project_root())
    git_tags = get_git_tags_at_head(project_root())

    if split == "test":
        if not args.skip_tag_check and "v0.9-exp-freeze" not in git_tags:
            raise RuntimeError(
                f"Refusing to unseal Test without git tag 'v0.9-exp-freeze' at HEAD! "
                f"Current tags at HEAD ({git_commit}): {git_tags}"
            )
        out_summary_dir = resolve_test_output_dir(summary_dir, force=args.force)
    else:
        out_summary_dir = summary_dir / "val_dryrun"
        out_summary_dir.mkdir(parents=True, exist_ok=True)

    df = load_split(split)
    label_cfg = load_label_config()
    labels = list(label_cfg["labels"])
    texts = [combine_title_abstract(t, a) for t, a in zip(df["title"].tolist(), df["abstract"].tolist())]
    y_true = make_multihot_matrix(df, labels)
    primary_idx = make_primary_indices(df, labels)
    cb_mask = df["cross_boundary_revision"].to_numpy(dtype=bool)
    latex_counts = df["latex_count"].to_numpy(dtype=np.int32)
    sample_100 = texts[:100]

    # Collect eligible runs
    run_dirs: list[Path] = []
    for meta_path in sorted(models_root.glob("*/meta.json")):
        meta = read_json(meta_path)
        if meta.get("is_smoke") or meta.get("is_ablation_pilot"):
            continue
        run_dirs.append(meta_path.parent)
    if not run_dirs:
        raise RuntimeError(f"No eligible runs found in {models_root}")

    # Precompute SciBERT untruncated masks once for keep & strip (shared across all SciBERT runs!)
    scibert_tok = AutoTokenizer.from_pretrained("allenai/scibert_scivocab_uncased", use_fast=True)
    scibert_tok.add_special_tokens({"additional_special_tokens": ["[MATH]"]})
    untrunc_cache: dict[tuple[str, str, int | None], np.ndarray] = {}

    eval_records: dict[str, dict[str, Any]] = {}
    paired_store: dict[tuple[str, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    run_ids: list[str] = []

    for run_dir in run_dirs:
        meta = read_json(run_dir / "meta.json")
        run_id = str(meta["run_id"])
        model_type = str(meta["model_type"])
        variant = str(meta["text_variant"])
        max_len = meta.get("max_len")
        seed = int(meta["seed"])
        thresholds = meta["thresholds"]
        run_ids.append(run_id)

        clf = load_classifier(run_dir, device="auto")
        probs = clf.predict_proba(texts).astype(np.float32, copy=False)

        mask_key = (model_type, variant, max_len)
        if mask_key not in untrunc_cache:
            untrunc_cache[mask_key] = _compute_untruncated_mask(
                model_type, texts, variant, max_len, tokenizer=scibert_tok if model_type == "scibert" else None
            )
        trunc_rate = float(1.0 - untrunc_cache[mask_key].mean())

        ev = evaluate_predictions(
            y_true,
            probs,
            thresholds,
            labels,
            primary_idx=primary_idx,
            cross_boundary_mask=cb_mask,
        )
        ev["truncation_rate"] = trunc_rate
        ev["split"] = split

        # Measure batch=1 latency on GPU (if neural + CUDA) and CPU for representative or first seed runs
        is_rep = bool(meta.get("is_release_rep", False))
        if is_rep or seed == 42:
            if model_type == "tfidf_lr":
                cpu_lat = measure_latency(clf, sample_100, warmup=10, repeats=100, sync_cuda=False)
                ev["latency_cpu"] = cpu_lat
                ev["latency_gpu"] = None
            else:
                if torch.cuda.is_available():
                    gpu_lat = measure_latency(clf, sample_100, warmup=10, repeats=100, sync_cuda=True)
                    ev["latency_gpu"] = gpu_lat
                else:
                    ev["latency_gpu"] = None
                # Also measure CPU latency on representative models (fewer repeats for SciBERT CPU to stay crisp)
                if is_rep:
                    cpu_clf = load_classifier(run_dir, device="cpu")
                    cpu_repeats = 30 if model_type == "scibert" else 100
                    cpu_lat = measure_latency(cpu_clf, sample_100, warmup=5, repeats=cpu_repeats, sync_cuda=False)
                    ev["latency_cpu"] = cpu_lat
                    del cpu_clf
                else:
                    ev["latency_cpu"] = None

        # Persist per-run metrics & predictions
        if split == "test" and not args.force:
            write_json(run_dir / "metrics_test.json", ev)
            pred_df = pd.DataFrame(probs, columns=labels)
            pred_df.insert(0, "arxiv_id", df["arxiv_id"].tolist())
            pred_df.to_parquet(run_dir / "predictions_test.parquet", index=False)
        elif split == "test" and args.force:
            write_json(out_summary_dir / f"metrics_test_{run_id}.json", ev)
        else:
            write_json(out_summary_dir / f"metrics_val_dryrun_{run_id}.json", ev)

        paired_store[(str(meta["exp_id"]), model_type)].setdefault(seed, {})[variant] = {
            "scores": probs,
            "thresholds": thresholds,
            "untruncated": untrunc_cache[mask_key],
            "run_id": run_id,
        }
        eval_records[run_id] = ev
        print(
            f"[eval:{split}] {run_id} | Macro-AP={ev['macro_ap']:.4f} | Micro-F1={ev['micro_f1']:.4f} | "
            f"Macro-F1={ev['macro_f1']:.4f} | Top1={ev['top1_primary']:.4f} | "
            f"Strict-AP={ev['strict_sensitivity']['strict_macro_ap']:.4f} | trunc={trunc_rate:.4f}",
            flush=True,
        )

        del clf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Exp-4: Three-layer LaTeX ablation across all matched (exp_id, model_type, seed) pairs!
    ablation_all: dict[str, Any] = {}
    ablation_rows: list[dict[str, Any]] = []
    for (exp_id, model_type), seed_map in sorted(paired_store.items()):
        paired_runs = []
        untrunc_keep = None
        untrunc_strip = None
        for s in sorted(seed_map.keys()):
            if "keep" in seed_map[s] and "strip" in seed_map[s]:
                k_item = seed_map[s]["keep"]
                st_item = seed_map[s]["strip"]
                paired_runs.append(
                    (s, k_item["scores"], k_item["thresholds"], st_item["scores"], st_item["thresholds"])
                )
                untrunc_keep = k_item["untruncated"]
                untrunc_strip = st_item["untruncated"]
        if not paired_runs:
            continue
        assert untrunc_keep is not None and untrunc_strip is not None
        abl = compute_latex_ablation(
            paired_runs,
            y_true=y_true,
            labels=labels,
            latex_counts=latex_counts,
            untruncated_keep_mask=untrunc_keep,
            untruncated_strip_mask=untrunc_strip,
            n_boot=1000,
        )
        key = f"{exp_id}_{model_type}"
        ablation_all[key] = abl
        # Flatten summary rows for CSV
        for layer_name, layer_obj in [("L1_full", abl["l1"]), ("L2_both_untruncated", abl["l2"])]:
            summ = layer_obj["summary"]
            ablation_rows.append(
                {
                    "exp_id": exp_id,
                    "model_type": model_type,
                    "layer": layer_name,
                    "group": "all",
                    "n_samples": int(layer_obj["n"]),
                    "n_seeds": len(paired_runs),
                    "delta_macro_ap_mean": summ["macro_ap"]["mean_diff"],
                    "delta_macro_ap_ci_low": summ["macro_ap"]["ci_low"],
                    "delta_macro_ap_ci_high": summ["macro_ap"]["ci_high"],
                    "delta_micro_f1_mean": summ["micro_f1"]["mean_diff"],
                    "delta_macro_f1_mean": summ["macro_f1"]["mean_diff"],
                    "trunc_rate_keep": abl["l2"]["truncation_rate_keep"],
                    "trunc_rate_strip": abl["l2"]["truncation_rate_strip"],
                }
            )
        for bin_name, bin_obj in abl["l3"].items():
            ablation_rows.append(
                {
                    "exp_id": exp_id,
                    "model_type": model_type,
                    "layer": "L3_density",
                    "group": bin_name,
                    "n_samples": int(bin_obj["n"]),
                    "n_seeds": len(paired_runs),
                    "delta_macro_ap_mean": bin_obj["delta_macro_ap"],
                    "delta_macro_ap_ci_low": None,
                    "delta_macro_ap_ci_high": None,
                    "delta_micro_f1_mean": bin_obj["delta_micro_f1"],
                    "delta_macro_f1_mean": bin_obj["delta_macro_f1"],
                    "trunc_rate_keep": abl["l2"]["truncation_rate_keep"],
                    "trunc_rate_strip": abl["l2"]["truncation_rate_strip"],
                }
            )
        # Also save model-specific CSV/JSON using Codex's helper
        save_latex_ablation_outputs(
            abl,
            out_summary_dir / f"latex_ablation_{key}.csv",
            out_summary_dir / f"latex_ablation_{key}.json",
        )

    abl_csv = out_summary_dir / "latex_ablation_paired.csv"
    abl_json = out_summary_dir / "latex_ablation_details.json"
    pd.DataFrame(ablation_rows).to_csv(abl_csv, index=False)
    write_json(abl_json, ablation_all)

    # Summarize all models into experiments_summary*.csv
    summary_paths = list(summarize(models_root, out_summary_dir).values())

    if split == "test":
        split_sha1 = resolve_project_path("data/processed/SPLITS_SHA1.txt").read_text(encoding="utf-8").strip()
        artifact_paths = [*summary_paths, abl_csv, abl_json]
        audit_path = write_test_audit(
            out_summary_dir,
            run_ids=run_ids,
            git_commit=git_commit,
            git_tags=git_tags,
            split_sha1=split_sha1,
            artifact_paths=artifact_paths,
            force=False,  # out_summary_dir is already resolved/reserved above
        )
        print(f"[final_test_eval] Sealed Test evaluation audit written to: {audit_path}")
    else:
        print(f"[final_test_eval] Val dry-run completed cleanly -> {out_summary_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
