#!/usr/bin/env bash
set -euo pipefail

PREDICT_SCRIPT="/Finetuning_model/Fnetuning_ReguBERT.py"
MODEL_PATH="/Pretrained model avaiable in google drive for each correspoidng species"
CHECKPOINT_PATH="/path/to/fientuned_model.pt"  # Few available in the drive
DATA_DIR="/path/to/data"   # must contain test.tsv and sequence_test.tsv
OUT_DIR="/path/to/predictions"
GPUS="0"

export CUDA_VISIBLE_DEVICES="$GPUS"
export TOKENIZERS_PARALLELISM=false

mkdir -p "$OUT_DIR"

for f in test.tsv sequence_test.tsv; do
  [[ -f "$DATA_DIR/$f" ]] || { echo "Missing $DATA_DIR/$f" >&2; exit 1; }
done

"$PYTHON_BIN" "$PREDICT_SCRIPT" \
  --model_name "$MODEL_PATH" \
  --checkpoint_path "$CHECKPOINT_PATH" \
  --test_only \
  --num_classes 2 \
  --num_additional_features 90 \        # Adjust accordign to your sequence length 
  --max_chars_per_token 30 \
  --batch_size 1500 \
  --learning_rate 1e-3 \
  --feature_projection_dim 128 \
  --dev_file "$DATA_DIR/test.tsv" \
  --test_file "$DATA_DIR/test.tsv" \
  --feature_prefix sequence \
  --output_dir "$OUT_DIR" \
  --require_cuda \
  --amp
