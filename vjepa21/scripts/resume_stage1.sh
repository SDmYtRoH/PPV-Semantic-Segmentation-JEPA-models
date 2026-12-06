#!/bin/bash
# Waits until slurmctld is back, then submits the remaining stage 1 decoder runs as plain
# independent jobs (no job arrays, no dependencies: slurmctld crashed with SIGABRT at 17:34
# on 2026-10-18 right when a dependent array was being started).
# RAM is sized per config and the two image-mode DPT runs start only after the clip-mode DPT
# runs have finished, so at most ~330 GB RAM / 48 CPUs / 48 shards are reserved at once.
cd /home/ds754an/dp/ZS_2026/code
until scontrol ping 2>/dev/null | grep -q "is UP"; do sleep 60; done
echo "$(date +%F_%T) slurmctld UP"
scancel 7208 7210 2>/dev/null
submit() {  # CACHE CFG MEM
  CACHE=$1 CFG=$2 sbatch --parsable --export=ALL --mem=$3 jobs/train_cached.slurm
}
for t in 0 1; do echo "vid16 cfg $t -> $(submit feats_vid16 $t 24G)"; done
for t in 2 3; do echo "vid16 cfg $t -> $(submit feats_vid16 $t 40G)"; done
D1=$(submit feats_vid16 4 100G); D2=$(submit feats_vid16 5 100G)
echo "vid16 cfg 4 -> $D1, cfg 5 -> $D2"
# wait for the clip-mode DPT jobs to leave the queue (tolerates temporary controller outages)
while true; do
  q=$(squeue -h -u ds754an -o %i 2>/dev/null) || { sleep 60; continue; }
  echo "$q" | grep -qxE "$D1|$D2" || break
  sleep 60
done
for t in 4 5; do echo "img cfg $t -> $(submit feats_img $t 100G)"; done
echo "$(date +%F_%T) done"
