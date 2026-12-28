"""Neural training pipelines for Exp-2 (Word2Vec + TextCNN) and Exp-3 (SciBertMultiLabel)."""

from __future__ import annotations

import copy
import csv
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from mal.config import project_root, resolve_project_path
from mal.data.build_dataset import (
    load_label_config,
    load_split,
    make_multihot_matrix,
    make_primary_indices,
)
from mal.data.clean import clean_text, combine_title_abstract
from mal.data.tokenize import tokenize
from mal.evaluation.evaluate import evaluate_predictions
from mal.evaluation.metrics import compute_metrics
from mal.evaluation.thresholds import tune_thresholds
from mal.models.base import resolve_device
from mal.models.scibert import SciBertClassifier, SciBertMultiLabel
from mal.models.textcnn import TextCnnClassifier, TextCnnNet, build_vocab, encode_tokens
from mal.training.w2v import train_word2vec_embeddings
from mal.utils import (
    SHANGHAI_TZ,
    get_env_versions,
    get_git_commit,
    now_iso,
    read_json,
    set_seed,
    write_json,
)


def build_linear_warmup_decay_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.06,
) -> LambdaLR:
    """Linear warmup over warmup_ratio of total_steps, then linear decay strictly to 0.0 at final step."""
    total = max(int(total_steps), 1)
    warmup = int(round(total * float(warmup_ratio)))
    if warmup >= total:
        warmup = max(total - 1, 0)

    def lr_lambda(step: int) -> float:
        if step >= total:
            return 0.0
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        denom = max(total - warmup, 1)
        return max(0.0, float(total - step) / float(denom))

    return LambdaLR(optimizer, lr_lambda)


def compute_pos_weight(
    y_train: np.ndarray,
    *,
    mode: str = "unweighted",
    clip: float = 5.0,
) -> torch.Tensor | None:
    """Compute BCEWithLogitsLoss pos_weight strictly on Train labels (D-08)."""
    if mode == "unweighted":
        return None
    if mode != "clip5":
        raise ValueError(f"Unsupported pos_weight_mode: {mode!r}")
    pos = np.maximum(y_train.sum(axis=0).astype(np.float64), 1.0)
    neg = np.maximum(len(y_train) - pos, 1.0)
    weights = np.clip(neg / pos, 1.0, float(clip))
    return torch.tensor(weights, dtype=torch.float32)


class _TextCnnDataset(Dataset):
    def __init__(self, ids: np.ndarray, targets: np.ndarray) -> None:
        self.ids = ids
        self.targets = targets

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.ids[idx], dtype=torch.long),
            torch.tensor(self.targets[idx], dtype=torch.float32),
        )


class _PreTokenizedBertDataset(Dataset):
    def __init__(self, input_ids: list[list[int]], targets: np.ndarray) -> None:
        self.input_ids = input_ids
        self.targets = targets

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> tuple[list[int], np.ndarray]:
        return self.input_ids[idx], self.targets[idx]


def _make_dynamic_bert_collator(pad_token_id: int):
    def collate(batch: list[tuple[list[int], np.ndarray]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_len = max(len(x[0]) for x in batch)
        # Round up to multiple of 8 for tensor-core efficiency on RTX 5070
        max_len = ((max_len + 7) // 8) * 8
        bs = len(batch)
        ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
        mask = torch.zeros((bs, max_len), dtype=torch.long)
        ys = np.empty((bs, len(batch[0][1])), dtype=np.float32)
        for i, (seq, y) in enumerate(batch):
            seq_len = len(seq)
            ids[i, :seq_len] = torch.tensor(seq, dtype=torch.long)
            mask[i, :seq_len] = 1
            ys[i] = y
        return ids, mask, torch.from_numpy(ys)

    return collate


def _prepare_cleaned_texts(df, variant: str) -> list[str]:
    return [
        clean_text(combine_title_abstract(t, a), variant=variant).text
        for t, a in zip(df["title"].tolist(), df["abstract"].tolist())
    ]


def _write_history_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _eval_textcnn_probs(model: TextCnnNet, loader: DataLoader, device: torch.device, use_bf16: bool) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for ids, _ in loader:
            ids = ids.to(device, non_blocking=False)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(ids)
            chunks.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)


def _eval_scibert_probs(model: SciBertMultiLabel, loader: DataLoader, device: torch.device, use_bf16: bool) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for ids, mask, _ in loader:
            ids = ids.to(device, non_blocking=False)
            mask = mask.to(device, non_blocking=False)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(ids, mask)
            chunks.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)


def train_textcnn(
    cfg: dict[str, Any],
    *,
    seed: int = 42,
    smoke: bool = False,
    output_root: str | Path = "outputs/models",
) -> Path:
    """Train Exp-2 Word2Vec + TextCNN strictly on Train/Val."""
    t0 = time.perf_counter()
    set_seed(seed, deterministic=bool(cfg.get("deterministic", True)))
    device = resolve_device("auto")
    use_bf16 = device.type == "cuda" and str(cfg.get("amp", "bf16")) == "bf16" and torch.cuda.is_bf16_supported()

    label_cfg = load_label_config()
    labels = list(label_cfg["labels"])
    variant = str(cfg["text_variant"])
    max_len = int(cfg.get("max_len", 256))

    train_df = load_split("train")
    val_df = load_split("val")
    if smoke:
        train_df = train_df.iloc[:64].reset_index(drop=True)
        val_df = val_df.iloc[:64].reset_index(drop=True)

    train_clean = _prepare_cleaned_texts(train_df, variant)
    val_clean = _prepare_cleaned_texts(val_df, variant)
    train_tokens = [tokenize(t) for t in train_clean]
    val_tokens = [tokenize(t) for t in val_clean]

    y_train = make_multihot_matrix(train_df, labels)
    y_val = make_multihot_matrix(val_df, labels)
    val_primary = make_primary_indices(val_df, labels)

    vocab_cfg = cfg["vocab"]
    vocab = build_vocab(
        train_tokens,
        min_count=1 if smoke else int(vocab_cfg.get("min_count", 3)),
        max_size=int(vocab_cfg.get("max_size", 80000)),
    )

    w2v_cfg = cfg["w2v"]
    w2v_t0 = time.perf_counter()
    emb_matrix, w2v_stats = train_word2vec_embeddings(
        train_tokens,
        vocab,
        vector_size=int(w2v_cfg.get("vector_size", 200)),
        window=int(w2v_cfg.get("window", 5)),
        min_count=1 if smoke else int(w2v_cfg.get("min_count", 3)),
        sg=int(w2v_cfg.get("sg", 1)),
        epochs=1 if smoke else int(w2v_cfg.get("epochs", 10)),
        seed=seed,
    )
    w2v_sec = time.perf_counter() - w2v_t0
    print(f"[exp2 textcnn {variant} s{seed}] W2V trained in {w2v_sec:.1f}s | {w2v_stats}", flush=True)

    x_train = np.asarray([encode_tokens(toks, vocab, max_len) for toks in train_tokens], dtype=np.int64)
    x_val = np.asarray([encode_tokens(toks, vocab, max_len) for toks in val_tokens], dtype=np.int64)

    tr_cfg = cfg["training"]
    batch_size = int(tr_cfg.get("batch_size", 64))
    max_epochs = 1 if smoke else int(tr_cfg.get("max_epochs", 20))
    patience = int(tr_cfg.get("patience", 3))
    grad_clip = float(cfg.get("grad_clip", 1.0))

    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        _TextCnnDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=gen,
    )
    val_loader = DataLoader(
        _TextCnnDataset(x_val, y_val),
        batch_size=max(batch_size * 2, 128),
        shuffle=False,
        num_workers=0,
    )

    m_cfg = cfg["model"]
    model = TextCnnNet(
        vocab_size=len(vocab),
        num_labels=len(labels),
        embed_dim=int(m_cfg.get("embed_dim", 200)),
        kernel_sizes=tuple(m_cfg.get("kernel_sizes", [3, 4, 5])),
        num_filters=int(m_cfg.get("num_filters", 128)),
        dropout=float(m_cfg.get("dropout", 0.5)),
        freeze_embed=bool(m_cfg.get("freeze_embed", False)),
    )
    with torch.no_grad():
        model.embedding.weight.copy_(torch.from_numpy(emb_matrix))
    model.to(device)

    loss_cfg = cfg.get("loss", {})
    pos_mode = str(loss_cfg.get("pos_weight_mode", "unweighted"))
    pos_weight = compute_pos_weight(y_train, mode=pos_mode, clip=float(loss_cfg.get("pos_weight_clip", 5.0)))
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device) if pos_weight is not None else None)
    optimizer = AdamW(
        model.parameters(),
        lr=float(tr_cfg.get("lr", 1e-3)),
        weight_decay=float(cfg.get("optim", {}).get("weight_decay", 0.01)),
    )

    best_ap = -1.0
    best_epoch = 1
    best_state: dict[str, torch.Tensor] | None = None
    best_val_probs: np.ndarray | None = None
    no_improve = 0
    history: list[dict[str, Any]] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, max_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        n_samples = 0
        for ids, targets in train_loader:
            ids = ids.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(ids)
                loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total_loss += float(loss.item()) * len(ids)
            n_samples += len(ids)

        train_loss = total_loss / max(n_samples, 1)
        val_probs = _eval_textcnn_probs(model, val_loader, device, use_bf16)
        val_m = compute_metrics(y_val, val_probs, 0.5, labels, primary_idx=val_primary)
        ep_sec = time.perf_counter() - ep_t0
        val_ap = float(val_m["macro_ap"])

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_macro_ap": round(val_ap, 6),
                "val_micro_f1_05": round(float(val_m["micro_f1"]), 6),
                "val_macro_f1_05": round(float(val_m["macro_f1"]), 6),
                "val_top1_primary": round(float(val_m["top1_primary"]), 6),
                "epoch_sec": round(ep_sec, 2),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        print(
            f"[exp2 textcnn {variant} s{seed}] epoch {epoch:02d}/{max_epochs} | "
            f"loss={train_loss:.4f} | val_macro_ap={val_ap:.4f} | {ep_sec:.1f}s",
            flush=True,
        )

        if val_ap > best_ap:
            best_ap = val_ap
            best_epoch = epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            best_val_probs = val_probs
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[exp2 textcnn {variant} s{seed}] Early stop at epoch {epoch} (best={best_epoch})", flush=True)
                break

    assert best_state is not None and best_val_probs is not None
    model.load_state_dict(best_state)
    thresholds = tune_thresholds(y_val, best_val_probs, labels)
    val_eval = evaluate_predictions(
        y_val,
        best_val_probs,
        thresholds,
        labels,
        primary_idx=val_primary,
        cross_boundary_mask=val_df["cross_boundary_revision"].to_numpy(),
    )

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    )
    elapsed_min = (time.perf_counter() - t0) / 60.0
    stamp = datetime.now(SHANGHAI_TZ).strftime("%Y%m%d-%H%M%S")
    smoke_suffix = "_smoke" if smoke else ""
    run_id = f"{cfg['exp_id']}_textcnn_{variant}_s{seed}{smoke_suffix}_{stamp}"
    run_dir = resolve_project_path(output_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    split_sha1 = resolve_project_path("data/processed/SPLITS_SHA1.txt").read_text(encoding="utf-8").strip()
    raw_meta = read_json(resolve_project_path("data/processed/raw_snapshot_meta.json"))

    clf = TextCnnClassifier(
        model=model,
        vocab=vocab,
        labels=labels,
        text_variant=variant,
        max_len=max_len,
        device=str(device),
        meta={
            "format_version": "1.1",
            "run_id": run_id,
            "exp_id": str(cfg["exp_id"]),
            "model_type": "textcnn",
            "base_model": "word2vec_sg200_textcnn",
            "text_variant": variant,
            "labels": labels,
            "thresholds": thresholds,
            "max_len": max_len,
            "seed": int(seed),
            "best_epoch": int(best_epoch),
            "pos_weight_mode": pos_mode,
            "w2v_stats": w2v_stats,
            "w2v_sec": round(w2v_sec, 2),
            "train_time_min": round(elapsed_min, 3),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "val_metrics": {
                "macro_ap": float(val_eval["macro_ap"]),
                "micro_f1": float(val_eval["micro_f1"]),
                "macro_f1": float(val_eval["macro_f1"]),
                "top1_primary": float(val_eval["top1_primary"]),
            },
            "split_sha1": split_sha1,
            "raw_snapshot_sha256": str(raw_meta.get("sha256", "")),
            "git_commit": get_git_commit(project_root()),
            "created_at": now_iso(),
            "versions": get_env_versions(),
            "is_smoke": bool(smoke),
        },
    )
    clf.save(run_dir)
    _write_history_csv(run_dir / "history.csv", history)
    np.save(run_dir / "val_probs.npy", best_val_probs)
    write_json(run_dir / "metrics_val.json", val_eval)
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump({**cfg, "seed": seed, "smoke": smoke}, f, sort_keys=False)

    print(
        f"[exp2 textcnn {variant} s{seed}] Saved {run_dir.name} | best_ep={best_epoch} | "
        f"Val Macro-AP={val_eval['macro_ap']:.4f}, Micro-F1={val_eval['micro_f1']:.4f}, "
        f"Macro-F1={val_eval['macro_f1']:.4f} | weights={clf.meta['weights_mb']:.2f} MB | "
        f"time={elapsed_min:.2f} min",
        flush=True,
    )
    return run_dir


def train_scibert(
    cfg: dict[str, Any],
    *,
    seed: int = 42,
    smoke: bool = False,
    output_root: str | Path = "outputs/models",
) -> Path:
    """Train Exp-3 custom SciBertMultiLabel strictly on Train/Val with bf16 & dynamic padding."""
    t0 = time.perf_counter()
    set_seed(seed, deterministic=bool(cfg.get("deterministic", True)))
    device = resolve_device("auto")
    use_bf16 = device.type == "cuda" and str(cfg.get("amp", "bf16")) == "bf16" and torch.cuda.is_bf16_supported()

    label_cfg = load_label_config()
    labels = list(label_cfg["labels"])
    variant = str(cfg["text_variant"])
    max_len = int(cfg.get("max_len", 384))
    base_model_id = str(cfg.get("base_model", "allenai/scibert_scivocab_uncased"))

    train_df = load_split("train")
    val_df = load_split("val")
    if smoke:
        train_df = train_df.iloc[:64].reset_index(drop=True)
        val_df = val_df.iloc[:64].reset_index(drop=True)

    train_clean = _prepare_cleaned_texts(train_df, variant)
    val_clean = _prepare_cleaned_texts(val_df, variant)
    y_train = make_multihot_matrix(train_df, labels)
    y_val = make_multihot_matrix(val_df, labels)
    val_primary = make_primary_indices(val_df, labels)

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, use_fast=True)
    tokenizer.add_special_tokens({"additional_special_tokens": ["[MATH]"]})

    # Pre-tokenize once (fast Rust tokenizer takes ~1.5s for 35k rows)
    train_ids: list[list[int]] = []
    val_ids: list[list[int]] = []
    for i in range(0, len(train_clean), 1024):
        enc = tokenizer(train_clean[i : i + 1024], truncation=True, max_length=max_len, padding=False)
        train_ids.extend(enc["input_ids"])
    for i in range(0, len(val_clean), 1024):
        enc = tokenizer(val_clean[i : i + 1024], truncation=True, max_length=max_len, padding=False)
        val_ids.extend(enc["input_ids"])

    tr_cfg = cfg["training"]
    batch_size = int(tr_cfg.get("batch_size", 16))
    grad_accum = max(int(tr_cfg.get("grad_accum", 1)), 1)
    max_epochs = 1 if smoke else int(tr_cfg.get("max_epochs", 4))
    patience = int(tr_cfg.get("patience", 1))
    grad_clip = float(cfg.get("grad_clip", 1.0))

    collate = _make_dynamic_bert_collator(int(tokenizer.pad_token_id or 0))
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        _PreTokenizedBertDataset(train_ids, y_train),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate,
        generator=gen,
    )
    val_loader = DataLoader(
        _PreTokenizedBertDataset(val_ids, y_val),
        batch_size=max(batch_size * 2, 32),
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )

    backbone = AutoModel.from_pretrained(base_model_id)
    backbone.resize_token_embeddings(len(tokenizer))
    if bool(tr_cfg.get("gradient_checkpointing", False)) and hasattr(backbone, "gradient_checkpointing_enable"):
        backbone.gradient_checkpointing_enable()

    m_cfg = cfg.get("model", {})
    model = SciBertMultiLabel(
        backbone=backbone,
        num_labels=len(labels),
        dropout=float(m_cfg.get("dropout", 0.1)),
    ).to(device)

    loss_cfg = cfg.get("loss", {})
    pos_mode = str(loss_cfg.get("pos_weight_mode", "unweighted"))
    pos_weight = compute_pos_weight(y_train, mode=pos_mode, clip=float(loss_cfg.get("pos_weight_clip", 5.0)))
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device) if pos_weight is not None else None)

    optimizer = AdamW(
        model.parameters(),
        lr=float(tr_cfg.get("lr", 3e-5)),
        weight_decay=float(cfg.get("optim", {}).get("weight_decay", 0.01)),
    )
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = steps_per_epoch * max_epochs
    scheduler = build_linear_warmup_decay_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_ratio=float(tr_cfg.get("warmup_ratio", 0.06)),
    )

    best_ap = -1.0
    best_epoch = 1
    best_state: dict[str, torch.Tensor] | None = None
    best_val_probs: np.ndarray | None = None
    no_improve = 0
    history: list[dict[str, Any]] = []
    steady_sps: float | None = None
    epoch1_sec: float | None = None

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, max_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        n_samples = 0
        optimizer.zero_grad(set_to_none=True)

        # Steady-state throughput measurement after 10 warmup batches on epoch 1 (D-12)
        steady_t0: float | None = None
        steady_samples = 0

        for step_idx, (ids, mask, targets) in enumerate(train_loader, start=1):
            if epoch == 1 and step_idx == 11:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                steady_t0 = time.perf_counter()

            ids = ids.to(device)
            mask = mask.to(device)
            targets = targets.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(ids, mask)
                loss = criterion(logits, targets) / grad_accum
            loss.backward()

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            bs_cur = len(ids)
            total_loss += float(loss.item()) * grad_accum * bs_cur
            n_samples += bs_cur
            if steady_t0 is not None:
                steady_samples += bs_cur

            if step_idx % 500 == 0:
                el = time.perf_counter() - ep_t0
                print(
                    f"[exp3 scibert {variant} s{seed}] ep {epoch} step {step_idx}/{len(train_loader)} | "
                    f"avg_loss={total_loss/n_samples:.4f} | lr={optimizer.param_groups[0]['lr']:.2e} | {el:.1f}s",
                    flush=True,
                )

        if epoch == 1 and steady_t0 is not None and steady_samples > 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            steady_sps = steady_samples / max(time.perf_counter() - steady_t0, 1e-6)

        train_loss = total_loss / max(n_samples, 1)
        val_probs = _eval_scibert_probs(model, val_loader, device, use_bf16)
        val_m = compute_metrics(y_val, val_probs, 0.5, labels, primary_idx=val_primary)
        ep_sec = time.perf_counter() - ep_t0
        if epoch == 1:
            epoch1_sec = ep_sec
        val_ap = float(val_m["macro_ap"])

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_macro_ap": round(val_ap, 6),
                "val_micro_f1_05": round(float(val_m["micro_f1"]), 6),
                "val_macro_f1_05": round(float(val_m["macro_f1"]), 6),
                "val_top1_primary": round(float(val_m["top1_primary"]), 6),
                "epoch_sec": round(ep_sec, 2),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        print(
            f"[exp3 scibert {variant} s{seed}] epoch {epoch}/{max_epochs} | "
            f"loss={train_loss:.4f} | val_macro_ap={val_ap:.4f} | val_top1={val_m['top1_primary']:.4f} | "
            f"ep_sec={ep_sec:.1f}s" + (f" | steady_sps={steady_sps:.1f}" if steady_sps and epoch == 1 else ""),
            flush=True,
        )

        if val_ap > best_ap:
            best_ap = val_ap
            best_epoch = epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            best_val_probs = val_probs
            no_improve = 0
        else:
            no_improve += 1
            if no_improve > patience:
                print(f"[exp3 scibert {variant} s{seed}] Early stop at epoch {epoch} (best={best_epoch})", flush=True)
                break

    assert best_state is not None and best_val_probs is not None
    model.load_state_dict(best_state)
    thresholds = tune_thresholds(y_val, best_val_probs, labels)
    val_eval = evaluate_predictions(
        y_val,
        best_val_probs,
        thresholds,
        labels,
        primary_idx=val_primary,
        cross_boundary_mask=val_df["cross_boundary_revision"].to_numpy(),
    )

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    )
    elapsed_min = (time.perf_counter() - t0) / 60.0
    stamp = datetime.now(SHANGHAI_TZ).strftime("%Y%m%d-%H%M%S")
    smoke_suffix = "_smoke" if smoke else ""
    run_id = f"{cfg['exp_id']}_scibert_{variant}_s{seed}{smoke_suffix}_{stamp}"
    run_dir = resolve_project_path(output_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    split_sha1 = resolve_project_path("data/processed/SPLITS_SHA1.txt").read_text(encoding="utf-8").strip()
    raw_meta = read_json(resolve_project_path("data/processed/raw_snapshot_meta.json"))

    clf = SciBertClassifier(
        model=model,
        tokenizer=tokenizer,
        labels=labels,
        text_variant=variant,
        max_len=max_len,
        device=str(device),
        meta={
            "format_version": "1.1",
            "run_id": run_id,
            "exp_id": str(cfg["exp_id"]),
            "model_type": "scibert",
            "base_model": base_model_id,
            "text_variant": variant,
            "labels": labels,
            "thresholds": thresholds,
            "max_len": max_len,
            "seed": int(seed),
            "best_epoch": int(best_epoch),
            "pos_weight_mode": pos_mode,
            "steady_samples_per_sec": round(steady_sps, 2) if steady_sps is not None else None,
            "epoch1_sec": round(epoch1_sec, 2) if epoch1_sec is not None else None,
            "peak_vram_mb": round(peak_vram_mb, 1),
            "train_time_min": round(elapsed_min, 3),
            "val_metrics": {
                "macro_ap": float(val_eval["macro_ap"]),
                "micro_f1": float(val_eval["micro_f1"]),
                "macro_f1": float(val_eval["macro_f1"]),
                "top1_primary": float(val_eval["top1_primary"]),
            },
            "split_sha1": split_sha1,
            "raw_snapshot_sha256": str(raw_meta.get("sha256", "")),
            "git_commit": get_git_commit(project_root()),
            "created_at": now_iso(),
            "versions": get_env_versions(),
            "is_smoke": bool(smoke),
        },
    )
    clf.save(run_dir, fp16=True)
    _write_history_csv(run_dir / "history.csv", history)
    np.save(run_dir / "val_probs.npy", best_val_probs)
    write_json(run_dir / "metrics_val.json", val_eval)
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump({**cfg, "seed": seed, "smoke": smoke}, f, sort_keys=False)

    # Free GPU memory cleanly between sequential runs
    del model, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"[exp3 scibert {variant} s{seed}] Saved {run_dir.name} | best_ep={best_epoch} | "
        f"Val Macro-AP={val_eval['macro_ap']:.4f}, Micro-F1={val_eval['micro_f1']:.4f}, "
        f"Macro-F1={val_eval['macro_f1']:.4f} | weights={clf.meta['weights_mb']:.2f} MB | "
        f"peak_vram={peak_vram_mb:.0f} MB | time={elapsed_min:.2f} min",
        flush=True,
    )
    return run_dir


def train_neural_model(
    cfg: dict[str, Any],
    *,
    seed: int = 42,
    smoke: bool = False,
    output_root: str | Path = "outputs/models",
) -> Path:
    model_type = str(cfg["model_type"])
    if model_type == "textcnn":
        return train_textcnn(cfg, seed=seed, smoke=smoke, output_root=output_root)
    if model_type == "scibert":
        return train_scibert(cfg, seed=seed, smoke=smoke, output_root=output_root)
    raise ValueError(f"Unsupported neural model_type: {model_type!r}")
