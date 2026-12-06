#!/bin/bash
#SBATCH --job-name=zs_stage2
#SBATCH --partition=gpu_short
#SBATCH --account=perun26012561
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Stage 2 (LP-FT): start from the stage 1 DPT decoder (trained on the frozen encoder), unfreeze
# the last K encoder blocks and train both; encoder lr 10x lower than the decoder lr.
# Clip of 16 frames, measurement-level split 70/15/15.
#   K=2 sbatch --export=ALL jobs_perun/stage2.slurm
# Optional: EPOCHS (default 15), LR (decoder, 1e-4), BACKBONE_LR (1e-5), INIT (stage 1 best.pt)
# Resources = fair share of one GPU on a PERUN AI node (128 cores, 2.3 TB RAM, 8x H200).

set -euo pipefail
PROJ=/mnt/home/dmshke874/dp/zs_2026
DATA=/mnt/scratch/dmshke874/zs_2026/revision_8
K=${K:?set K (number of last encoder blocks to unfreeze)}
RUN=s2_vid16_dpt_K${K}_${SLURM_JOB_ID}

# project venv (see jobs_perun/venv.slurm); conda on PERUN is broken after the home move
source "$PROJ/venv/bin/activate"
export OMP_NUM_THREADS=1
cd "$PROJ/code"
echo "node $(hostname)  gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)  $(date)"

python -m vjepa_seg.train_seg \
  --data_root "$DATA" --csv "$DATA/frames_label_full_final_all.csv" \
  --split_json "$PROJ/code/splits/measurement_70_15_15.json" \
  --vjepa_repo "$PROJ/third_party/vjepa2" \
  --ckpt "$PROJ/weights/vjepa2_1_vitb_dist_vitG_384.pt" \
  --out_dir "$PROJ/outputs/stage2/$RUN" \
  --init_from "${INIT:-$PROJ/outputs/stage1/base_dpt_vid16_dgx/best.pt}" \
  --decoder dpt --clip_len 16 --unfreeze_last_blocks "$K" \
  --epochs ${EPOCHS:-15} --lr ${LR:-1e-4} --backbone_lr ${BACKBONE_LR:-1e-5} \
  --batch_size 8 --num_workers 15 --save_preds 16
echo "finished $(date)"
