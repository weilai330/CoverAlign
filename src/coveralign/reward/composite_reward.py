"""Composite reward utilities for CoverAlign.

The project intentionally keeps the reward stack small and reproducible:
PickScore, HPSv2, Aesthetic Score, and CLIP Score.  This module only
normalizes/combines scores that have already been computed by local scorers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np


DEFAULT_WEIGHTS = {
    "pickscore": 0.35,
    "hpsv2": 0.30,
    "aesthetic": 0.20,
    "clip_score": 0.15,
}


@dataclass(frozen=True)
class RewardWeights:
    pickscore: float = 0.35
    hpsv2: float = 0.30
    aesthetic: float = 0.20
    clip_score: float = 0.15

    def as_dict(self) -> dict[str, float]:
        return {
            "pickscore": self.pickscore,
            "hpsv2": self.hpsv2,
            "aesthetic": self.aesthetic,
            "clip_score": self.clip_score,
        }


def zscore(values: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return (values - values.mean()) / (values.std() + eps)


def minmax(values: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return (values - values.min()) / (values.max() - values.min() + eps)


def normalize_group(
    rows: list[Mapping[str, float]],
    metric_names: Iterable[str] = DEFAULT_WEIGHTS.keys(),
    method: str = "zscore",
) -> list[dict[str, float]]:
    """Return normalized metric dicts for a candidate group of one prompt."""
    metric_names = list(metric_names)
    arr = {m: np.asarray([float(r[m]) for r in rows], dtype=np.float32) for m in metric_names}
    norm_fn = zscore if method == "zscore" else minmax
    normalized = {m: norm_fn(v) for m, v in arr.items()}
    out: list[dict[str, float]] = []
    for i in range(len(rows)):
        out.append({f"{m}_norm": float(normalized[m][i]) for m in metric_names})
    return out


def composite_reward(
    row: Mapping[str, float],
    weights: Mapping[str, float] | RewardWeights = DEFAULT_WEIGHTS,
    suffix: str = "_norm",
) -> float:
    """Combine normalized metric columns into a single scalar reward."""
    if isinstance(weights, RewardWeights):
        weights = weights.as_dict()
    return float(sum(float(weights[k]) * float(row[f"{k}{suffix}"]) for k in weights))
