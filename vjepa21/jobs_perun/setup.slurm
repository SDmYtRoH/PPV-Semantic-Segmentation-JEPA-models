#!/bin/bash
#SBATCH --job-name=zs_setup
#SBATCH --partition=cpu_short
#SBATCH --account=perun26012561
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# One-time setup on PERUN (everything inside SLURM, nothing on the login node):
#   1) check internet from the compute node
#   2) keep the dataset ZIP in PROJECT storage (move it there from scratch, where rsync put it)
#   3) test + unzip it into scratch as the working copy for computations (no overwrite)
#   4) clone facebookresearch/vjepa2, download V-JEPA 2.1 ViT-B/16 weights
#   5) python env -> separate job jobs_perun/venv.slurm
# Storage per PERUN docs: datasets live in PROJECT, computations run on SCRATCH (purged after
# 60 days without access), HOME holds code/envs.
# Submit from /mnt/home/dmshke874/dp/zs_2026/code:  sbatch jobs_perun/setup.slurm

set -uo pipefail
PROJ=/mnt/home/dmshke874/dp/zs_2026
STORE=/mnt/project/perun26012561/zs_2026
SCR=/mnt/scratch/dmshke874/zs_2026
WEIGHTS_URL=https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt
WEIGHTS_SHA256=848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d  # same file as on DGX

echo "node $(hostname)  $(date)"
echo "== 1) internet"
NET=0
curl -sSI --max-time 15 https://github.com >/dev/null && curl -sSI --max-time 15 "$WEIGHTS_URL" >/dev/null && NET=1
echo "internet: $NET"

echo "== 2) dataset ZIP -> PROJECT"
ZIP=$STORE/revision_8.zip
mkdir -p "$STORE"
if [ -f "$SCR/revision_8.zip" ] && [ ! -f "$ZIP" ]; then
  cp "$SCR/revision_8.zip" "$ZIP.part" && mv "$ZIP.part" "$ZIP"
  if cmp -s "$SCR/revision_8.zip" "$ZIP"; then
    rm "$SCR/revision_8.zip"
    echo "moved to $ZIP"
  else
    echo "ERROR: copy in PROJECT differs, keeping scratch copy"; exit 1
  fi
fi
ls -la "$ZIP"

echo "== 3) unzip into scratch"
if [ -d "$SCR/revision_8/video_frames" ]; then
  echo "already unpacked: $SCR/revision_8"
else
  unzip -tq "$ZIP" 2>&1 | grep -av "mismatching\|continuing with" | tail -3
  unzip -q -n "$ZIP" -d "$SCR" 2>&1 | grep -av "mismatching\|continuing with" | tail -3
fi
echo "files: $(find "$SCR/revision_8" -type f | wc -l) (expected 276427)"
echo "videos: $(ls "$SCR/revision_8/video_frames" | wc -l) (expected 344)"

if [ "$NET" = 1 ]; then
  echo "== 4) vjepa2 repo + weights"
  mkdir -p "$PROJ/third_party" "$PROJ/weights"
  [ -d "$PROJ/third_party/vjepa2" ] || git clone -q https://github.com/facebookresearch/vjepa2.git "$PROJ/third_party/vjepa2"
  git -C "$PROJ/third_party/vjepa2" log -1 --format="vjepa2 commit %h %ci"
  W="$PROJ/weights/vjepa2_1_vitb_dist_vitG_384.pt"
  [ -f "$W" ] || { curl -sSfL -o "$W.part" "$WEIGHTS_URL" && mv "$W.part" "$W"; }
  echo "$WEIGHTS_SHA256  $W" | sha256sum -c -

  # 5) python env: see jobs_perun/venv.slurm (conda on PERUN is broken after the home move;
  #    an earlier version of this step ran pip outside any env and installed into ~/.local)
else
  echo "no internet on compute node: repo, weights and packages must be uploaded from the Mac"
fi
echo "done $(date)"
