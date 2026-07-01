# CoverAlign Experiment Report

## Task

Creative cover generation for content, events, e-commerce campaigns, and course thumbnails.

## Method

- Base model: SDXL
- Adapter: LoRA on UNet attention layers
- Stage 1: Diffusion-DPO on automatically built preference pairs
- Stage 2: GRPO-style group relative optimization through online candidate sampling + reward scoring + pair update

## Reward

Only four local metrics are used: PickScore, HPSv2, Aesthetic Score, CLIP Score.

## To fill after experiments

| Method | PickScore | HPSv2 | Aesthetic | CLIP | Composite |
|---|---:|---:|---:|---:|---:|
| SDXL | | | | | |
| SDXL + best-of-N | | | | | |
| DPO-LoRA | | | | | |
| DPO + GRPO-style | | | | | |

## Failure cases

TBD.
