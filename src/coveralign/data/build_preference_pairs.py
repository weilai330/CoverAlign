#!/usr/bin/env python
"""Build winner/loser image pairs from scored candidates.

Input JSONL format, one row per generated candidate:
{
  "prompt_id": "cover_001",
  "prompt": "...",
  "image_path": "data/candidates/cover_001/seed0.png",
  "pickscore": 0.23,
  "hpsv2": 0.31,
  "aesthetic": 6.2,
  "clip_score": 0.28
}

Output JSONL format expected by the refactored SDXL-DPO trainer:
{
  "caption": "...",
  "jpg_0": "/abs/path/to/winner.png",
  "jpg_1": "/abs/path/to/loser.png",
  "label_0": 1,
  "reward_0": 1.2,
  "reward_1": -0.4
}
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from coveralign.reward.composite_reward import DEFAULT_WEIGHTS, composite_reward, normalize_group


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_pairs(rows: list[dict], min_gap: float = 0.15, max_pairs_per_prompt: int = 2) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("prompt_id", row["prompt"]))].append(row)

    pairs: list[dict] = []
    for _, group in groups.items():
        if len(group) < 2:
            continue
        normalized = normalize_group(group, DEFAULT_WEIGHTS.keys(), method="zscore")
        enriched = []
        for row, norm in zip(group, normalized):
            merged = {**row, **norm}
            merged["reward"] = composite_reward(merged)
            enriched.append(merged)
        enriched.sort(key=lambda x: x["reward"], reverse=True)
        made = 0
        for winner in enriched:
            for loser in reversed(enriched):
                if winner["reward"] - loser["reward"] < min_gap:
                    continue
                pairs.append(
                    {
                        "caption": winner["prompt"],
                        "jpg_0": str(Path(winner["image_path"]).expanduser().resolve()),
                        "jpg_1": str(Path(loser["image_path"]).expanduser().resolve()),
                        "label_0": 1,
                        "reward_0": round(float(winner["reward"]), 6),
                        "reward_1": round(float(loser["reward"]), 6),
                        "prompt_id": winner.get("prompt_id"),
                    }
                )
                made += 1
                if made >= max_pairs_per_prompt:
                    break
            if made >= max_pairs_per_prompt:
                break
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--min_gap", type=float, default=0.15)
    parser.add_argument("--max_pairs_per_prompt", type=int, default=2)
    args = parser.parse_args()
    rows = read_jsonl(args.input)
    pairs = build_pairs(rows, args.min_gap, args.max_pairs_per_prompt)
    write_jsonl(pairs, args.output)
    print(f"wrote {len(pairs)} pairs -> {args.output}")


if __name__ == "__main__":
    main()
