
python -u main.py \
-n base_model_w_STAR \
--base configs/STAR.yaml \
-t False --gpus 0, \
--use_lora True \
--lora_rank 8 \
--lora_alpha 16 \
--style_id which_style \
--expand_style False \
--lora_save_dir ./checkpoints/lora_w_STAR \