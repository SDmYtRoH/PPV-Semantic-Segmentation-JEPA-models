#!/bin/bash
#SBATCH --job-name=zs_v2
#SBATCH --partition=gpu_short
#SBATCH --account=perun26012561
#SBATCH --qos=perun26012561
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Stage 1 (frozen encoder, DPT decoder) on data v2: frames_label_v2.csv (CSV + recovered CVAT tracks,
# scripts/recover_cvat_tracks.py) and the patient-level split splits/patient_v2_70_15_15.json.
# Parameters via the environment (one plain job per run, no arrays/dependencies):
#   TAG    name of the run (output dir outputs/v2_<TAG>_<jobid>)
#   CLIP   clip length (default 32)
#   EXTRA  extra train_seg.py arguments (default none)
#   SPLIT  split file in splits/ (default patient_v2_70_15_15.json; CV: patient_v2_cv5_fold<k>.json)
#   sbatch --job-name=zs_v2_c32 --export=ALL,TAG=c32,CLIP=32 jobs_perun/train_v2.slurm
# Clip 32 took 3.6 min/epoch on 5778 train frames (LUS-009); v2 has 6350 -> ~1 h for 15 epochs, limit 3 h.
# Clip 64 needs ~9 min/epoch: submit it with --time=05:00:00.

set -euo pipefail
PROJ=/mnt/home/dmshke874/dp/zs_2026
DATA=/mnt/scratch/dmshke874/zs_2026/revision_8
TAG=${TAG:-run}
CLIP=${CLIP:-32}
EXTRA=${EXTRA:-}
SPLIT=${SPLIT:-patient_v2_70_15_15.json}
OUT=$PROJ/outputs/v2_${TAG}_$SLURM_JOB_ID

source "$PROJ/venv/bin/activate"
export OMP_NUM_THREADS=1
cd "$PROJ/code"
echo "node $(hostname)  gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)  $(date)"
echo "TAG=$TAG CLIP=$CLIP SPLIT=$SPLIT EXTRA=$EXTRA"

# shellcheck disable=SC2086
python -m vjepa_seg.train_seg \
  --data_root "$DATA" --csv "$DATA/frames_label_v2.csv" \
  --split_json "$PROJ/code/splits/$SPLIT" \
  --vjepa_repo "$PROJ/third_party/vjepa2" --ckpt "$PROJ/weights/vjepa2_1_vitb_dist_vitG_384.pt" \
  --decoder dpt --clip_len "$CLIP" --batch_size 8 --num_workers 15 --save_preds 16 \
  --out_dir "$OUT/stage1" --unfreeze_last_blocks 0 --epochs 15 --lr 1e-3 $EXTRA

echo "finished $(date)"
