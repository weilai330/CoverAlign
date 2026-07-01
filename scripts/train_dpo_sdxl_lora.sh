#!/usr/bin/env bash
set -euo pipefail

# Edit paths/model/batch size in configs/sdxl_dpo_lora.yaml if needed.
accelerate launch src/train/train_sdxl_dpo_lora.py \
  --pretrained_model_name_or_path="stabilityai/stable-diffusion-xl-base-1.0" \
  --pretrained_vae_model_name_or_path="madebyollin/sdxl-vae-fp16-fix" \
  --train_data_file="data/pairs/preference_pairs.jsonl" \
  --output_dir="outputs/sdxl_dpo_lora" \
  --resolution=1024 \
  --mixed_precision="fp16" \
  --train_batch_size=2 \
  --gradient_accumulation_steps=4 \
  --gradient_checkpointing \
  --rank=8 \
  --learning_rate=1e-5 \
  --beta_dpo=5000 \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --max_train_steps=1000 \
  --checkpointing_steps=250 \
  --seed=42 \
  --report_to="tensorboard"
