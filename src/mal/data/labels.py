"""Label alias normalization, parsing, and Train-only deterministic label freezing (P0-02)."""

from __future__ import annotations

from collections import Counter
from typing import Any


def normalize_category(cat: str, aliases: dict[str, str]) -> str:
    """Apply arXiv category alias mapping (e.g., cs.NA -> math.NA, stat.TH -> math.ST)."""
    c = cat.strip()
    return aliases.get(c, c)


def parse_categories(
    categories_raw: str,
    aliases: dict[str, str],
    excluded: set[str],
    target_set: set[str] | None = None,
) -> tuple[str | None, list[str], list[str]]:
    """Parse raw arXiv `categories` string into (primary, target_labels, other_categories).

    - Preserves original order and deduplicates after alias mapping.
    - `primary` is the first normalized category (after alias mapping).
    - If `target_set` is provided, splits into `target_labels` (in target_set) and
      `other_categories` (not in target_set). Otherwise returns all non-excluded cats.
    """
    raw_tokens = [tok for tok in (categories_raw or "").split() if tok.strip()]
    if not raw_tokens:
        return None, [], []

    normalized: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        norm = normalize_category(tok, aliases)
        if norm not in seen:
            seen.add(norm)
            normalized.append(norm)

    primary = normalized[0]
    if target_set is None:
        kept = [c for c in normalized if c not in excluded]
        others = [c for c in normalized if c in excluded]
        return primary, kept, others

    labels = [c for c in normalized if c in target_set]
    others = [c for c in normalized if c not in target_set]
    return primary, labels, others


def freeze_target_labels_from_train(
    train_primaries: list[str],
    data_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically select & freeze 10-12 target labels using ONLY Train (2020-2022) counts.

    Rules (§3.3 / P0-02):
    - Count primary occurrences strictly on Train.
    - Keep candidate labels whose Train primary count >= min_train_primary (1500).
    - For each candidate below threshold, replace with highest-count backup label (>= threshold),
      breaking ties deterministically by lexicographic label code order.
    - Final labels sorted lexicographically for stable index order across all models.
    """
    counts = Counter(train_primaries)
    min_count = int(data_cfg["min_train_primary"])
    max_classes = int(data_cfg.get("max_target_classes", 12))
    min_classes = int(data_cfg.get("min_target_classes", 10))

    candidates = list(data_cfg["candidate_labels"])
    backups = list(data_cfg["backup_labels"])
    zh_map = {item["code"]: item["zh"] for item in candidates + backups}

    selected: list[str] = []
    dropped_candidates: list[dict[str, Any]] = []
    for item in candidates:
        code = item["code"]
        c = int(counts.get(code, 0))
        if c >= min_count:
            selected.append(code)
        else:
            dropped_candidates.append({"code": code, "train_primary_count": c})

    # Rank eligible backups by descending Train primary count, tie-break ascending code
    eligible_backups = sorted(
        [item["code"] for item in backups if int(counts.get(item["code"], 0)) >= min_count],
        key=lambda code: (-int(counts.get(code, 0)), code),
    )

    replacements: list[dict[str, Any]] = []
    for backup_code in eligible_backups:
        if len(selected) >= max_classes:
            break
        if backup_code not in selected:
            selected.append(backup_code)
            replacements.append(
                {"code": backup_code, "train_primary_count": int(counts.get(backup_code, 0))}
            )

    if len(selected) < min_classes:
        raise ValueError(
            f"Only {len(selected)} classes met min_train_primary={min_count} "
            f"(minimum required {min_classes}). Counts: {dict(counts.most_common(20))}"
        )

    selected = sorted(selected)
    return {
        "labels": selected,
        "zh_names": {code: zh_map.get(code, code) for code in selected},
        "aliases": dict(data_cfg["aliases"]),
        "excluded": list(data_cfg["excluded"]),
        "min_train_primary": min_count,
        "train_primary_counts": {code: int(counts.get(code, 0)) for code in selected},
        "dropped_candidates": dropped_candidates,
        "replacements": replacements,
        "selection_basis": "train_only_2020_2022",
    }
