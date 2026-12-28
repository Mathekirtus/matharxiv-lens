"""Word and formula attribution on one fixed, truncated sequence (P1-05, P1-12)."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import torch

from mal.data.clean import CleanResult, _find_math_spans
from mal.data.tokenize import tokenize_with_spans
from mal.models.scibert import SciBertClassifier
from mal.models.textcnn import TextCnnClassifier, encode_tokens


@dataclass
class _Unit:
    start: int
    end: int
    positions: list[int]


def _units(
    clean: CleanResult, offsets: list, boundary: int, wordpieces: bool, max_units: int,
) -> list[_Unit]:
    """Group visible token positions, retaining only their span in the original text."""
    text = clean.text
    formulas, _ = _find_math_spans(text)
    formulas.extend(m.span() for m in re.finditer(r"\[MATH\]", text))
    formulas.sort()
    units = []
    formula_idx = 0
    prev_end = 0
    prev_math = False
    for pos, (s, e) in enumerate(offsets):
        if s >= e:  # tokenizer-inserted CLS/SEP have no source characters
            continue
        while formula_idx < len(formulas) and formulas[formula_idx][1] <= s:
            formula_idx += 1
        in_math = formula_idx < len(formulas) and formulas[formula_idx][0] < e
        same_word = (
            wordpieces and not in_math and not prev_math
            and not any(ch.isspace() for ch in text[prev_end:s])
        )
        prev_end, prev_math = e, in_math
        if in_math:
            # TextCNN omits delimiters. Never extend a partial formula past truncation.
            s, formula_end = formulas[formula_idx]
            e = min(formula_end, boundary)
        start, end = clean.span_map[s][0], clean.span_map[e - 1][1]
        # All pieces of one formula (or decoded HTML entity) share a raw span.
        if units and (same_word or start < units[-1].end):
            units[-1].positions.append(pos)
            units[-1].end = max(units[-1].end, end)
        else:
            units.append(_Unit(start, end, [pos]))

    if len(units) <= max_units:
        return units
    merged = []
    for i in range(max_units):
        group = units[i * len(units) // max_units:(i + 1) * len(units) // max_units]
        positions = [p for unit in group for p in unit.positions]
        merged.append(_Unit(group[0].start, group[-1].end, positions))
    return merged


def explain_occlusion(
    clf: SciBertClassifier | TextCnnClassifier, raw_text: str, label_idx: int, *,
    top_k: int = 40, max_units: int = 160, batch_size: int = 32,
) -> list[dict]:
    """Select by absolute score change, then return signed weights in reading order."""
    if max_units < 1 or batch_size < 1:
        raise ValueError("max_units and batch_size must be positive")
    if not 0 <= label_idx < len(clf.labels):
        raise ValueError("Invalid label index")
    if top_k <= 0:
        return []
    clean = clf.clean(raw_text)
    if isinstance(clf, SciBertClassifier):
        encoded = clf.tokenizer(
            clean.text, return_offsets_mapping=True, truncation=True, max_length=clf.max_len,
            return_tensors="pt", return_token_type_ids=False,
        )
        ids, attention = encoded["input_ids"], encoded["attention_mask"]
        offsets = encoded["offset_mapping"][0].tolist()
        boundary = max((end for _, end in offsets), default=0)
        replacement = clf.tokenizer.mask_token_id
        if replacement is None:
            raise ValueError("SciBERT occlusion requires a mask token")
    elif isinstance(clf, TextCnnClassifier):
        tokens = tokenize_with_spans(clean.text)
        visible = tokens[:clf.max_len]
        offsets = [(s, e) for _, s, e in visible]
        boundary = len(clean.text)
        if len(tokens) > clf.max_len:
            boundary = offsets[-1][1]
        row = encode_tokens([t for t, _, _ in visible], clf.vocab, clf.max_len)
        ids = torch.tensor([row], dtype=torch.long)
        replacement = 1  # reserved <unk>
    else:
        raise TypeError("Occlusion requires SciBertClassifier or TextCnnClassifier")

    units = _units(clean, offsets, boundary, isinstance(clf, SciBertClassifier), max_units)
    if not units:
        return []

    # Row zero stays unmodified for the baseline. No deletion or re-tokenization.
    batch = ids.expand(len(units) + 1, -1).clone()
    for i, unit in enumerate(units, 1):
        batch[i, unit.positions] = replacement
    if isinstance(clf, SciBertClassifier):
        scores = clf.predict_proba_encoded(batch, attention.expand_as(batch), batch_size=batch_size)
    else:
        scores = np.concatenate([clf.predict_proba_ids(chunk) for chunk in batch.split(batch_size)])

    weights = scores[0, label_idx] - scores[1:, label_idx]
    best = sorted(range(len(units)), key=lambda i: -abs(weights[i]))[:top_k]
    return [
        {
            "start": units[i].start, "end": units[i].end,
            "token": raw_text[units[i].start:units[i].end],
            "weight": float(weights[i]), "label": clf.labels[label_idx],
        }
        for i in sorted(best)
    ]
