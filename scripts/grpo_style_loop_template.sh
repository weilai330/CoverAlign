#!/usr/bin/env bash
set -euo pipefail
# Fill GENERATE_CMD with your local sampler + four reward scorers.
# It must create the path passed as {scored}.
GENERATE_CMD='echo TODO generate and score round {round} to {scored}'
TRAIN_CMD='accelerate launch src/train/train_sdxl_dpo_lora.py --pretrained_model_name_or_path stabilityai/stable-diffusion-xl-base-1.0 --pretrained_vae_model_name_or_path madebyollin/sdxl-vae-fp16-fix --train_data_file {pairs} --output_dir outputs/sdxl_dpo_grpo_style_round{round} --mixed_precision fp16 --train_batch_size 2 --gradient_accumulation_steps 4 --gradient_checkpointing --rank 8 --learning_rate 5e-6 --beta_dpo 5000 --max_train_steps 300 --checkpointing_steps 150 --seed 42 --report_to tensorboard'
PYTHONPATH=src python -m coveralign.train.grpo_style_loop \
  --rounds 2 \
  --generate_cmd "$GENERATE_CMD" \
  --train_cmd "$TRAIN_CMD"
