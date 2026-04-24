
python -u main.py \
-n base_model_w_STAR \
--base configs/STAR.yaml \
-t True --gpus 0, \
--use_lora True \
--lora_rank 8 \
--lora_alpha 16 \
--style_id which_style \
--expand_style True \
--save_lora_every 1 \
--lora_save_dir lora_models_dir