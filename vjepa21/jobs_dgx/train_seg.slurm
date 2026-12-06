#!/bin/bash
#SBATCH --job-name=vjepa21_seg
#SBATCH --partition=dgx
#SBATCH --gres=shard:15
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# V-JEPA 2.1 ViT-B/16 + segmentation decoder on the full APVV_Lung revision_8.
# Settings come from env vars (pass with `VAR=... sbatch --export=ALL jobs/train_seg.slurm`;
# do not put comma-separated values into --export=...):
#   RUN, DECODER (linear|dpt), CLIP_LEN, FEAT_LAYERS, UNFREEZE (K last blocks, 0 = frozen),
#   EPOCHS, LR, BACKBONE_LR, BATCH, SPLIT_JSON, EXTRA (any extra args)

set -euo pipefail
ROOT=/home/ds754an/dp/ZS_2026
PY=$HOME/miniconda3/envs/vjepa21/bin/python
DATA_ROOT=${DATA_ROOT:-$ROOT/data/APVV_Lung/revision_8}
RUN=${RUN:-seg}_${SLURM_JOB_ID}

cd "$ROOT/code"
$PY -m vjepa_seg.train_seg \
  --data_root "$DATA_ROOT" --csv "${CSV:-$DATA_ROOT/frames_label_full_final_all.csv}" \
  --split_json "${SPLIT_JSON:-}" \
  --vjepa_repo "$ROOT/third_party/vjepa2" \
  --ckpt "$ROOT/weights/vjepa2_1_vitb_dist_vitG_384.pt" \
  --out_dir "$ROOT/outputs/$RUN" \
  --decoder ${DECODER:-linear} --clip_len ${CLIP_LEN:-16} --feat_layers ${FEAT_LAYERS:-last} \
  --unfreeze_last_blocks ${UNFREEZE:-0} \
  --epochs ${EPOCHS:-20} --lr ${LR:-1e-3} --backbone_lr ${BACKBONE_LR:-1e-5} \
  --batch_size ${BATCH:-8} --num_workers 14 ${EXTRA:-}
