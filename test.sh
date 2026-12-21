#!/usr/bin/env bash
set -eu
python -u main.py -n base_model_w_STAR --base configs/STAR.yaml \
    -t False --gpus 0, --use_lora True --lora_rank 8 --lora_alpha 16 \
    --style_id "${2:?supply the style name}" --style_weights "${1:?supply the exported weights}" \
    --expand_style False
