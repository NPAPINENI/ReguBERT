#!/bin/bash

"$PYTHON" /Pretrained_Model/pretraining_ReguBERT.py\
  --input_csv_path "/HUMAN_GENOME_700bp.tsv" \               #Any species data with Chromosome, start, end and Sequence
  --output_dir "/output_folder/" \
  --remap_bw_path "/Human_Remap_Bigwig_File.bw" \            #corresponding bigwig file for htat species
  --max_chars_per_token 30 \                                 #hard cap for word length
  --mlm_probability 0.15 \      
  --mfm_probability 0.15 \
  --feature_noise_std 0.0 \
  --per_device_train_batch_size 60 \
  --per_device_eval_batch_size 60 \
  --learning_rate 3e-4 \
  --weight_decay 0.01 \
  --num_train_epochs 10 \
  --warmup_ratio 0.06 \
  --seed 42 \
  --tie_mfm_to_mlm \     
  --zero_features_when_masked \    
  --lambda_mlm 0.0 \    
  --lambda_mfm 1.0
