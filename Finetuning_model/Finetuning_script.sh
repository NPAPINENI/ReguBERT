#!/usr/bin/env bash
set -euo pipefail

TRAIN_SCRIPT="/Finetuning_model/Fnetuning_ReguBERT.py"
MODEL_PATH="/Pretrained model from drive in correspoidng species"
DATA_DIR="/path/to/tf_folders"
OUT_DIR="/path/to/outputs"
GPUS="0"

export CUDA_VISIBLE_DEVICES="$GPUS"
export TOKENIZERS_PARALLELISM=false
N_GPU=$(awk -F, '{print NF}' <<< "$GPUS")

for TF_PATH in "$DATA_DIR"/*/; do
  TF=$(basename "$TF_PATH")

  if [[ ! -f "$TF_PATH/train.tsv" || ! -f "$TF_PATH/dev.tsv" ]]; then
    echo "Skipping $TF (missing train.tsv or dev.tsv)"
    continue
  fi

  for wp in 0.1; do
    for wd in 0.005 0.01 0.001; do
      for lr in 1e-3 1e-5; do         # add the learning rates according to your model
        out="$OUT_DIR/$TF/lr_$lr-wd_$wd-wp_$wp"
        echo "Running $TF: lr=$lr wd=$wd wp=$wp"
        "$PYTHON_BIN" "$TRAIN_SCRIPT" \
          --model_name "$MODEL_PATH" \
          --num_classes 2 \
          --num_additional_features 512 \
          --max_chars_per_token 30 \
          --batch_size 3200 \
          --learning_rate "$lr" \
          --epochs 10 \
          --hidden_dropout_prob 0.1 \
          --feature_projection_dim 128 \
          --train_file "$TF_PATH/train.tsv" \
          --dev_file "$TF_PATH/dev.tsv" \
          --feature_prefix sequence \
          --output_dir "$out" \
          --tb_log_dir "$out" \
          --summary_dir "$out" \
          --warmup_proportion "$wp" \
          --weight_decay "$wd" \
          --seed 42 \
          --logging_steps 100 \
          --save_steps 500 \
          --eval_steps 100 \
          --wandb_project "tfbs_$TF" \
          --wandb_tags "$TF" \
          --n_gpu "$N_GPU" \
          --require_cuda
      done
    done
  done
done
