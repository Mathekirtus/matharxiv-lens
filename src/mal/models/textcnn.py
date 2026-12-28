"""TextCNN with a deterministic vocabulary and fixed-length token encoding."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mal.data.tokenize import tokenize
from mal.models.base import NeuralClassifier, count_params_m
from mal.utils import read_json, write_json

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def build_vocab(
    token_lists: Iterable[Iterable[str]], min_count: int = 3, max_size: int = 80000
) -> dict[str, int]:
    """Count special tokens towards max_size and reserve space for observed [MATH]."""
    counts = Counter(t for tokens in token_lists for t in tokens)
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    capacity = max_size - len(vocab)
    if capacity < int("[MATH]" in counts):
        raise ValueError("max_size cannot fit the required special tokens")
    tokens = sorted(
        (t for t, n in counts.items() if t not in vocab and (n >= min_count or t == "[MATH]")),
        key=lambda t: (-counts[t], t),
    )[:capacity]
    if "[MATH]" in counts and "[MATH]" not in tokens:
        tokens[-1] = "[MATH]"
    for token in tokens:
        vocab[token] = len(vocab)
    return vocab


def encode_tokens(tokens: Sequence[str], vocab: dict[str, int], max_len: int) -> list[int]:
    ids = [vocab.get(t, 1) for t in tokens[:max_len]]
    return ids + [0] * (max_len - len(ids))


class TextCnnNet(nn.Module):
    def __init__(
        self, vocab_size: int, num_labels: int, embed_dim: int = 200,
        kernel_sizes: Sequence[int] = (3, 4, 5), num_filters: int = 128,
        dropout: float = 0.5, freeze_embed: bool = False,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embedding.weight.requires_grad_(not freeze_embed)
        self.kernel_sizes = tuple(kernel_sizes)
        self.convs = nn.ModuleList(
            nn.Conv1d(embed_dim, num_filters, k) for k in self.kernel_sizes
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(num_filters * len(self.kernel_sizes), num_labels)

    def encode(self, input_ids: torch.Tensor) -> torch.Tensor:
        missing = max(self.kernel_sizes) - input_ids.size(1)
        if missing > 0:
            input_ids = F.pad(input_ids, (0, missing))
        x = self.embedding(input_ids).transpose(1, 2)
        return torch.cat([F.relu(conv(x)).amax(dim=2) for conv in self.convs], dim=1)

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.encode(input_ids).float(), dim=1)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(self.encode(input_ids)))


class TextCnnClassifier(NeuralClassifier):
    model_type = "textcnn"

    def __init__(
        self, model: TextCnnNet, vocab: dict[str, int], labels: list[str],
        text_variant: str = "keep", max_len: int = 256, device: str = "auto",
        batch_size: int = 128, meta: dict | None = None,
    ):
        super().__init__(model, labels, text_variant, max_len, device, batch_size, meta)
        self.vocab = vocab

    def _tokenize(self, cleaned: list[str]) -> tuple[torch.Tensor]:
        ids = [encode_tokens(tokenize(t), self.vocab, self.max_len) for t in cleaned]
        return (torch.tensor(ids, dtype=torch.long),)

    def predict_proba_ids(self, input_ids: torch.Tensor) -> np.ndarray:
        return self._infer(
            (input_ids[i:i + self.batch_size],) for i in range(0, len(input_ids), self.batch_size)
        )

    def save(self, run_dir: str | Path) -> None:
        run_dir = Path(run_dir)
        weights = run_dir / "weights"
        weights.mkdir(parents=True, exist_ok=True)
        model = self.model
        torch.save(model.state_dict(), weights / "textcnn.pt")
        write_json(weights / "vocab.json", self.vocab)
        write_json(weights / "model_arch.json", {
            "vocab_size": model.embedding.num_embeddings,
            "num_labels": model.classifier.out_features,
            "embed_dim": model.embedding.embedding_dim,
            "kernel_sizes": model.kernel_sizes,
            "num_filters": model.convs[0].out_channels,
            "dropout": model.dropout.p,
            "freeze_embed": not model.embedding.weight.requires_grad,
        })
        self._save_meta(run_dir, count_params_m(model))

    @classmethod
    def load(cls, run_dir: str | Path, device: str = "auto") -> TextCnnClassifier:
        run_dir = Path(run_dir)
        weights = run_dir / "weights"
        meta = read_json(run_dir / "meta.json")
        model = TextCnnNet(**read_json(weights / "model_arch.json"))
        model.load_state_dict(torch.load(weights / "textcnn.pt", map_location="cpu", weights_only=True))
        return cls(
            model, read_json(weights / "vocab.json"), meta["labels"],
            text_variant=meta["text_variant"], max_len=meta["max_len"], device=device, meta=meta,
        )
