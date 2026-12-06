#!/bin/bash
# Push code (not data) to DGX. No --delete: files removed locally stay on the server.
set -euo pipefail
LOCAL=/Users/dmytrosholtys/Study/ZS_2026/DP
REMOTE=tuke-dgx:/home/ds754an/dp/ZS_2026/code

rsync -av \
  --exclude 'data/' --exclude '.DS_Store' --exclude '__pycache__/' --exclude 'outputs/' --exclude 'logs/' \
  "$LOCAL/vjepa_seg" "$LOCAL/jobs" "$LOCAL/scripts" "$LOCAL/splits" "$REMOTE/"
