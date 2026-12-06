#!/bin/bash
# Push code (not data) from the Mac to PERUN. Runs locally; on PERUN only rsync receives files.
# No --delete: files removed locally stay on the server.
set -euo pipefail
LOCAL=/Users/dmytrosholtys/Study/ZS_2026/DP
REMOTE=tuke-hpc:/mnt/home/dmshke874/dp/zs_2026/code

rsync -av \
  --exclude 'data/' --exclude '.DS_Store' --exclude '__pycache__/' --exclude 'outputs/' \
  "$LOCAL/vjepa_seg" "$LOCAL/brats_seg" "$LOCAL/jobs_perun" "$LOCAL/splits" "$LOCAL/logs" "$REMOTE/"
