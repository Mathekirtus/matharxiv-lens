"""SciBERT with an explicit masked-mean classification head and local checkpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from mal.models.base import NeuralClassifier, count_params_m, resolve_device
from mal.utils import read_json, write_json


class SciBertMultiLabel(nn.Module):
    def __init__(self, backbone: PreTrainedModel, num_labels: int, dropout: float = 0.1):
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(backbone.config.hidden_size, num_labels)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask, return_dict=True
        ).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(self.encode(input_ids, attention_mask)))

    def save_pretrained(
        self, hf_dir: Path, tokenizer: PreTrainedTokenizerBase, *, fp16: bool = True
    ) -> None:
        hf_dir = Path(hf_dir)
        hf_dir.mkdir(parents=True, exist_ok=True)
        self.backbone.config.save_pretrained(hf_dir)
        tokenizer.save_pretrained(hf_dir)
        write_json(hf_dir / "model_arch.json", {
            "pooling": "mean",
            "dropout": self.dropout.p,
            "num_labels": self.classifier.out_features,
            "hidden_size": self.classifier.in_features,
            "dtype": "float16" if fp16 else "float32",
        })
        dtype = torch.float16 if fp16 else torch.float32
        state = {}
        for name, tensor in self.state_dict().items():
            # Independent CPU storage keeps every tied key valid for strict loading.
            state[name] = tensor.to(
                device="cpu", dtype=dtype if tensor.is_floating_point() else tensor.dtype,
                copy=True, memory_format=torch.contiguous_format,
            )
        save_file(state, hf_dir / "model.safetensors")

    @classmethod
    def from_pretrained(
        cls, hf_dir: Path, device: str = "cpu"
    ) -> tuple[SciBertMultiLabel, PreTrainedTokenizerBase]:
        hf_dir = Path(hf_dir)
        config = AutoConfig.from_pretrained(hf_dir, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(hf_dir, use_fast=True, local_files_only=True)
        arch = read_json(hf_dir / "model_arch.json")
        if arch["pooling"] != "mean" or arch["hidden_size"] != config.hidden_size:
            raise ValueError("Incompatible SciBERT pooling or hidden size")
        backbone = AutoModel.from_config(config)
        if len(tokenizer) != config.vocab_size:
            backbone.resize_token_embeddings(len(tokenizer))
        model = cls(backbone, arch["num_labels"], arch["dropout"]).float()
        model.load_state_dict(load_file(hf_dir / "model.safetensors"), strict=True)
        return model.to(resolve_device(device)).eval(), tokenizer


class SciBertClassifier(NeuralClassifier):
    model_type = "scibert"

    def __init__(
        self, model: SciBertMultiLabel, tokenizer: PreTrainedTokenizerBase, labels: list[str],
        text_variant: str = "keep", max_len: int = 384, device: str = "auto",
        batch_size: int = 32, meta: dict | None = None,
    ):
        # A newly registered [MATH] may be outside the original embedding table.
        if len(tokenizer) != model.backbone.config.vocab_size:
            model.backbone.resize_token_embeddings(len(tokenizer))
        super().__init__(model, labels, text_variant, max_len, device, batch_size, meta)
        self.tokenizer = tokenizer

    def _tokenize(self, cleaned: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.tokenizer(
            cleaned, padding=True, truncation=True, max_length=self.max_len,
            return_tensors="pt", return_token_type_ids=False,
        )
        return encoded["input_ids"], encoded["attention_mask"]

    def predict_proba_encoded(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, batch_size: int = 32
    ) -> np.ndarray:
        if batch_size <= 0 or attention_mask.shape != input_ids.shape:
            raise ValueError("Expected a positive batch_size and matching input and mask shapes")
        return self._infer(
            (input_ids[i:i + batch_size], attention_mask[i:i + batch_size])
            for i in range(0, len(input_ids), batch_size)
        )

    def save(self, run_dir: str | Path, *, fp16: bool = True) -> None:
        run_dir = Path(run_dir)
        self.model.save_pretrained(run_dir / "weights" / "hf", self.tokenizer, fp16=fp16)
        self._save_meta(run_dir, count_params_m(self.model))

    @classmethod
    def load(cls, run_dir: str | Path, device: str = "auto") -> SciBertClassifier:
        run_dir = Path(run_dir)
        meta = read_json(run_dir / "meta.json")
        model, tokenizer = SciBertMultiLabel.from_pretrained(run_dir / "weights" / "hf", device)
        return cls(
            model, tokenizer, meta["labels"], text_variant=meta["text_variant"],
            max_len=meta["max_len"], device=device, meta=meta,
        )
