#!/bin/bash
#SBATCH --job-name=zs_brats_cm
#SBATCH --partition=cpu_short
#SBATCH --account=perun26012561
#SBATCH --qos=perun26012561
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Contingency tables of a BraTS run on the test set (brats_seg/confusion.py): voxel label confusion matrix and
# scan- / slice-level detection per region. CPU only: reads test_preds/ of the run, no model inference.
#   RUN  training output dir (default: BRT-001, outputs/brats_auglora_140437); writes $RUN/confusion_test.json
# 170 scans: estimated 3-5 min, limit 30 min.

set -euo pipefail
PROJ=/mnt/home/dmshke874/dp/zs_2026
RUN=${RUN:-$PROJ/outputs/brats_auglora_140437}
source "$PROJ/venv/bin/activate"
export OMP_NUM_THREADS=1
cd "$PROJ/code"
echo "node $(hostname)  $(date)  RUN=$RUN"
python -m brats_seg.confusion --root /mnt/scratch/dmshke874/zs_2026/brats \
  --split_json splits/brats_patient_70_15_15.json --run_dir "$RUN"
echo "finished $(date)"
