#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src python -m coveralign.data.build_preference_pairs \
  --input data/candidates/scored_candidates.jsonl \
  --output data/pairs/preference_pairs.jsonl \
  --min_gap 0.15 \
  --max_pairs_per_prompt 2
