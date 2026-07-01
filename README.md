# CoverAlign

**CoverAlign** is a scenario-driven preference-alignment project for creative cover generation.  It fine-tunes **SDXL-LoRA** with a coarse-to-fine pipeline:

1. generate multiple candidates for cover prompts;
2. score them with PickScore, HPSv2, Aesthetic Score, and CLIP Score;
3. build winner/loser preference pairs automatically;
4. train an SDXL LoRA with Diffusion-DPO;
5. run a lightweight GRPO-style online stage by sampling groups, rescoring, and converting high/low group members into another short preference update.

## Why this is not just model reproduction

The project is built around a real content-production scenario: Xiaohongshu/Bilibili/e-commerce/course/event cover images.  The main contribution is the data + reward + alignment loop rather than simply running a public training script.

## Reward

```text
R = 0.35 * PickScore_norm
  + 0.30 * HPSv2_norm
  + 0.20 * Aesthetic_norm
  + 0.15 * CLIPScore_norm
```

Normalization is done inside each prompt group before constructing preference pairs.

## Repository layout

```text
configs/                 training and reward configs
data/prompts/            cover prompt seeds
data/candidates/         generated/scored candidates, ignored by git by default
data/pairs/              generated preference pairs
src/coveralign/          reusable data/reward/loss utilities
src/train/               SDXL-LoRA DPO trainer
scripts/                 runnable shell entry points
reports/                 experiment notes and final report
assets/                  README visualizations
```

## Quick start

```bash
pip install -r requirements.txt

# 1) Prepare scored candidates at data/candidates/scored_candidates.jsonl
# 2) Build preference pairs
bash scripts/build_pairs.sh

# 3) Train SDXL-LoRA with Diffusion-DPO
bash scripts/train_dpo_sdxl_lora.sh
```

Expected local pair format:

```json
{"caption":"...","jpg_0":"/abs/path/to/winner.png","jpg_1":"/abs/path/to/loser.png","label_0":1}
```

## Planned experiments

| ID | Method | Purpose |
|---|---|---|
| E0 | SDXL baseline | generation baseline |
| E1 | SDXL + best-of-N | reranking baseline |
| E2 | SDXL + DPO-LoRA | coarse preference learning |
| E3 | SDXL + DPO-LoRA + GRPO-style | online group relative refinement |

## Metrics

- PickScore
- HPSv2
- Aesthetic Score
- CLIP Score
- composite reward
- bad-case ratio and qualitative grids
