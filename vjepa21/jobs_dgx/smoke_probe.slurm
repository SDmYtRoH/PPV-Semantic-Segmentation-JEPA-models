#!/bin/bash
#SBATCH --job-name=vjepa21_smoke
#SBATCH --partition=dgx
#SBATCH --gres=shard:8
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Smoke test: V-JEPA 2.1 ViT-B/16 load + forward checks + tiny frozen linear probe run.
# Submit from /home/ds754an/dp/ZS_2026/code:  sbatch jobs/smoke_probe.slurm

set -euo pipefail
ROOT=/home/ds754an/dp/ZS_2026
PY=$HOME/miniconda3/envs/vjepa21/bin/python

cd "$ROOT/code"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv

$PY -m vjepa_seg.train_seg \
  --data_root "${DATA_ROOT:-$ROOT/data/APVV_Lung/revision_8}" \
  --csv "${CSV:-$ROOT/data/APVV_Lung/revision_8/frames_label_full_final_all.csv}" \
  --split_json "${SPLIT_JSON:-}" \
  --vjepa_repo "$ROOT/third_party/vjepa2" \
  --ckpt "$ROOT/weights/vjepa2_1_vitb_dist_vitG_384.pt" \
  --out_dir "$ROOT/outputs/smoke_${SLURM_JOB_ID}" \
  --clip_len ${CLIP_LEN:-16} --decoder ${DECODER:-linear} --unfreeze_last_blocks ${UNFREEZE:-0} \
  --batch_size 4 --epochs 2 --max_steps 30 --num_workers 4 \
  --save_preds 2 --smoke
