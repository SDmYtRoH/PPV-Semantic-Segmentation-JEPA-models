#!/bin/bash
#SBATCH --job-name=vjepa21_extract
#SBATCH --partition=dgx
#SBATCH --gres=shard:15
#SBATCH --cpus-per-task=32
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Stage 1 cache: frozen V-JEPA 2.1 ViT-B/16 tokens (layers 2,5,8,11) for every annotated frame.
#   CLIP_LEN=16 NAME=feats_vid16 sbatch --export=ALL jobs/extract_features.slurm
# Optional: LIMIT=N (smoke), SPLIT_JSON

set -euo pipefail
ROOT=/home/ds754an/dp/ZS_2026
PY=$HOME/miniconda3/envs/vjepa21/bin/python
DATA_ROOT=${DATA_ROOT:-$ROOT/data/APVV_Lung/revision_8}

cd "$ROOT/code"
$PY -m vjepa_seg.extract_features \
  --data_root "$DATA_ROOT" --csv "$DATA_ROOT/frames_label_full_final_all.csv" \
  --split_json "${SPLIT_JSON:-$ROOT/code/splits/measurement_70_15_15.json}" \
  --vjepa_repo "$ROOT/third_party/vjepa2" \
  --ckpt "$ROOT/weights/vjepa2_1_vitb_dist_vitG_384.pt" \
  --out_dir "$ROOT/cache/${NAME:?set NAME}" \
  --clip_len ${CLIP_LEN:-16} --batch_size 16 --num_workers 30 --limit ${LIMIT:-0}
