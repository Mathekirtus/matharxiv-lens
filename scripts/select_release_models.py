"""Select unique release representative weight per model family STRICTLY on Val Macro-AP (P1-11).

Must be executed BEFORE unsealing Test (`v0.9-exp-freeze`).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

from mal.config import project_root, resolve_project_path
from mal.utils import get_git_commit, now_iso, read_json, write_json


def select_representatives(models_root: Path) -> list[dict[str, Any]]:
    groups: dict[str, list[tuple[float, str, dict[str, Any]]]] = defaultdict(list)
    for meta_path in sorted(models_root.glob("*/meta.json")):
        meta = read_json(meta_path)
        if meta.get("is_smoke") or meta.get("is_ablation_pilot"):
            continue
        exp_id = str(meta["exp_id"])
        val_ap = float(meta["val_metrics"]["macro_ap"])
        run_id = str(meta["run_id"])
        groups[exp_id].append((val_ap, run_id, meta))

    reps: list[dict[str, Any]] = []
    for exp_id in sorted(groups.keys()):
        # Highest Val Macro-AP, tie-break deterministically by ascending run_id
        cands = sorted(groups[exp_id], key=lambda x: (-x[0], x[1]))
        best_ap, best_run_id, best_meta = cands[0]
        reps.append(
            {
                "exp_id": exp_id,
                "model_type": best_meta["model_type"],
                "text_variant": best_meta["text_variant"],
                "seed": int(best_meta["seed"]),
                "run_id": best_run_id,
                "val_macro_ap": float(best_ap),
                "val_micro_f1": float(best_meta["val_metrics"]["micro_f1"]),
                "val_macro_f1": float(best_meta["val_metrics"]["macro_f1"]),
                "weights_mb": float(best_meta.get("weights_mb", 0.0)),
                "selection_rule": "highest_val_macro_ap_before_test_unseal",
            }
        )
    return reps


def main() -> int:
    parser = argparse.ArgumentParser(description="Lock release representative models strictly by Val Macro-AP.")
    parser.add_argument("--models-root", default="outputs/models")
    parser.add_argument("--output", default="outputs/summary/release_manifest.json")
    args = parser.parse_args()

    models_root = resolve_project_path(args.models_root)
    reps = select_representatives(models_root)
    if not reps:
        raise RuntimeError(f"No eligible trained models found in {models_root}")

    rep_ids = {r["run_id"] for r in reps}
    # Mark is_release_rep in each model's meta.json so summarize.py reflects it automatically
    for meta_path in sorted(models_root.glob("*/meta.json")):
        meta = read_json(meta_path)
        if meta.get("is_smoke") or meta.get("is_ablation_pilot"):
            continue
        meta["is_release_rep"] = str(meta.get("run_id")) in rep_ids
        write_json(meta_path, meta)

    split_sha1 = resolve_project_path("data/processed/SPLITS_SHA1.txt").read_text(encoding="utf-8").strip()
    manifest = {
        "created_at": now_iso(),
        "selection_basis": "val_only_before_test_unseal",
        "split_sha1": split_sha1,
        "git_commit": get_git_commit(project_root()),
        "representatives": reps,
        "release_artifacts": [],
    }
    out_path = resolve_project_path(args.output)
    write_json(out_path, manifest)
    print(f"[select_release_models] Locked {len(reps)} representatives -> {out_path}")
    for r in reps:
        print(
            f"  {r['exp_id']} ({r['model_type']} {r['text_variant']} s{r['seed']}): "
            f"{r['run_id']} | Val Macro-AP={r['val_macro_ap']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
