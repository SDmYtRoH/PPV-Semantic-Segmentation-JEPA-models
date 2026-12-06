#!/bin/bash
#SBATCH --job-name=zs_stage1
#SBATCH --partition=gpu_short
#SBATCH --account=perun26012561
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Stage 1 on one H200: (1) cache frozen V-JEPA 2.1 ViT-B/16 features once, (2) train the 6
# decoder configs on the cache in parallel on the same GPU (each needs only a few GB).
# Resources = fair share of one GPU on a PERUN AI node (128 cores, 2.3 TB RAM, 8x H200).
#   CLIP_LEN=16 sbatch --export=ALL jobs_perun/stage1.slurm      (clip of 16 frames)
#   CLIP_LEN=1  sbatch --export=ALL jobs_perun/stage1.slurm      (single frame)
# Optional: EPOCHS (default 30), CONFIGS_IDX (default "0 1 2 3 4 5")

set -euo pipefail
PROJ=/mnt/home/dmshke874/dp/zs_2026
SCR=/mnt/scratch/dmshke874/zs_2026
DATA=$SCR/revision_8
CLIP_LEN=${CLIP_LEN:-16}
NAME=$([ "$CLIP_LEN" = 1 ] && echo feats_img || echo feats_vid$CLIP_LEN)
CACHE=$SCR/cache/$NAME

# project venv (see jobs_perun/venv.slurm); conda on PERUN is broken after the home move
source "$PROJ/venv/bin/activate"
export OMP_NUM_THREADS=4
cd "$PROJ/code"
echo "node $(hostname)  gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)  $(date)"

if [ -f "$CACHE/info.json" ]; then
  echo "cache exists: $CACHE"
else
  python -m vjepa_seg.extract_features \
    --data_root "$DATA" --csv "$DATA/frames_label_full_final_all.csv" \
    --split_json "$PROJ/code/splits/measurement_70_15_15.json" \
    --vjepa_repo "$PROJ/third_party/vjepa2" \
    --ckpt "$PROJ/weights/vjepa2_1_vitb_dist_vitG_384.pt" \
    --out_dir "$CACHE" --clip_len "$CLIP_LEN" --batch_size 32 --num_workers 14
fi

CONFIGS=(
  "linear last     1e-3"
  "linear last     5e-3"
  "linear 2,5,8,11 1e-3"
  "linear 2,5,8,11 5e-3"
  "dpt    all      3e-4"
  "dpt    all      1e-3"
)
mkdir -p "$PROJ/outputs/stage1" logs
for i in ${CONFIGS_IDX:-0 1 2 3 4 5}; do
  read -r DECODER LAYERS LR <<< "${CONFIGS[$i]}"
  RUN=s1_${NAME#feats_}_${DECODER}_${LAYERS//,/}_lr${LR}
  python -m vjepa_seg.train_cached --cache_dir "$CACHE" --out_dir "$PROJ/outputs/stage1/$RUN" \
    --decoder "$DECODER" --feat_layers "$LAYERS" --lr "$LR" --epochs ${EPOCHS:-30} \
    --batch_size 32 --num_workers 2 > "logs/${RUN}_${SLURM_JOB_ID}.log" 2>&1 &
  echo "started $RUN (pid $!)"
done
wait
echo "all decoders finished $(date)"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
