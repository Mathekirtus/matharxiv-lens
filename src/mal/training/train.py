"""Unified training CLI: python -m mal.training.train --config <yaml> [--seed <int>] [--smoke]."""

from __future__ import annotations

import argparse
from pathlib import Path

from mal.config import load_yaml


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a MathArXiv-Lens classification model.")
    parser.add_argument("--config", required=True, help="Path to experiment YAML config.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--smoke", action="store_true", help="64-sample Train/Val smoke run (NEVER touches Test).")
    parser.add_argument("--output-root", default="outputs/models", help="Model run output directory.")
    parser.add_argument("--pos-weight-mode", default=None, choices=["unweighted", "clip5"], help="Override loss pos_weight_mode for neural models.")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    if args.pos_weight_mode is not None:
        cfg.setdefault("loss", {})["pos_weight_mode"] = args.pos_weight_mode

    model_type = str(cfg["model_type"])
    if model_type == "tfidf_lr":
        from mal.training.train_sklearn import train_tfidf_lr

        run_dir = train_tfidf_lr(cfg, seed=seed, smoke=args.smoke, output_root=args.output_root)
    elif model_type in ("textcnn", "scibert"):
        from mal.training.train_nn import train_neural_model

        run_dir = train_neural_model(cfg, seed=seed, smoke=args.smoke, output_root=args.output_root)
    else:
        raise ValueError(f"Unsupported model_type: {model_type!r}")

    print(f"[train] Completed run: {Path(run_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
