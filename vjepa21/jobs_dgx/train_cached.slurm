#!/bin/bash
#SBATCH --job-name=vjepa21_dec
#SBATCH --partition=dgx
#SBATCH --gres=shard:8
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Stage 1 decoder on cached features (frozen encoder). One job = one config (CFG = index in CONFIGS).
# Plain jobs only: no arrays/dependencies (slurmctld crashed while starting a dependent array).
#   CACHE=feats_vid16 CFG=0 sbatch --export=ALL jobs/train_cached.slurm             (linear, 40G RAM)
#   CACHE=feats_vid16 CFG=4 sbatch --export=ALL --mem=100G jobs/train_cached.slurm  (DPT reads all 4 layers;
#   enough RAM keeps the ~85 GB train cache in page cache instead of re-reading it from disk every epoch)
# Optional: EPOCHS (default 30), TAG

set -euo pipefail
ROOT=/home/ds754an/dp/ZS_2026
PY=$HOME/miniconda3/envs/vjepa21/bin/python

CONFIGS=(
  "linear last     1e-3"
  "linear last     5e-3"
  "linear 2,5,8,11 1e-3"
  "linear 2,5,8,11 5e-3"
  "dpt    all      3e-4"
  "dpt    all      1e-3"
)
read -r DECODER LAYERS LR <<< "${CONFIGS[${CFG:?set CFG}]}"
RUN=s1_${CACHE#feats_}_${DECODER}_${LAYERS//,/}_lr${LR}${TAG:-}

cd "$ROOT/code"
$PY -m vjepa_seg.train_cached \
  --cache_dir "$ROOT/cache/${CACHE:?set CACHE}" \
  --out_dir "$ROOT/outputs/stage1/$RUN" \
  --decoder "$DECODER" --feat_layers "$LAYERS" --lr "$LR" \
  --epochs ${EPOCHS:-30} --batch_size 32 --num_workers 7
