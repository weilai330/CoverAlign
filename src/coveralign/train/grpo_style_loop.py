#!/usr/bin/env python
"""Lightweight GRPO-style refinement loop for CoverAlign.

This is an orchestration script, not a new RL framework.  For each online round:
1. generate K images per prompt with the current SDXL-LoRA;
2. score candidates with the four local reward metrics;
3. normalize rewards inside each prompt group;
4. convert best-vs-worst group members into preference pairs;
5. launch a short SDXL-LoRA Diffusion-DPO update.

The scorer/generator commands are passed in as shell commands so the project can
reuse the user's local PickScore/HPSv2/Aesthetic/CLIP implementations.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def run(cmd: str) -> None:
    print(f"\n[CoverAlign] $ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--generate_cmd", required=True, help="Command that writes scored_candidates_round{round}.jsonl")
    parser.add_argument("--train_cmd", required=True, help="Command that trains from preference_pairs_round{round}.jsonl")
    parser.add_argument("--work_dir", type=Path, default=Path("outputs/grpo_style"))
    parser.add_argument("--min_gap", type=float, default=0.10)
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    for r in range(args.rounds):
        scored = args.work_dir / f"scored_candidates_round{r}.jsonl"
        pairs = args.work_dir / f"preference_pairs_round{r}.jsonl"
        run(args.generate_cmd.format(round=r, scored=scored, pairs=pairs))
        run(
            "PYTHONPATH=src python -m coveralign.data.build_preference_pairs "
            f"--input {scored} --output {pairs} --min_gap {args.min_gap} --max_pairs_per_prompt 1"
        )
        run(args.train_cmd.format(round=r, scored=scored, pairs=pairs))


if __name__ == "__main__":
    main()
