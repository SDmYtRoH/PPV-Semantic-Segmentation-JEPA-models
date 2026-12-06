#!/bin/bash
#SBATCH --job-name=zs_brats_prep
#SBATCH --partition=cpu_short
#SBATCH --account=perun26012561
#SBATCH --qos=perun26012561
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Unzip the BraTS archive (project storage) to scratch and convert FLAIR + seg to uint8 .npy (brats_seg/prepare.py).
# 8.2 GB zip, 1,145 cases; estimated 20-40 min on 16 CPUs, limit 1.5 h. CPU only.

set -euo pipefail
PROJ=/mnt/home/dmshke874/dp/zs_2026
source "$PROJ/venv/bin/activate"
export OMP_NUM_THREADS=1
cd "$PROJ/code"
echo "node $(hostname)  $(date)"
python -m brats_seg.prepare --zip /mnt/project/perun26012561/zs_2026/brats/filtered_dataset.zip \
  --out /mnt/scratch/dmshke874/zs_2026/brats --workers 16
du -sh /mnt/scratch/dmshke874/zs_2026/brats/*
echo "finished $(date)"
