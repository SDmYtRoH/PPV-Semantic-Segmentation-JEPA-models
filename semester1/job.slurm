#!/bin/bash
################################################################################
# PERUN Job Script with Automatic Scratch
# Results will be synced to ~/results_job_$JOBID/ after completion
################################################################################

#SBATCH --job-name=data_preprocessing
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=CPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --time=02:00:00

# ===================================================================
# Activate automatic scratch (REQUIRED for fast I/O!)
# ===================================================================
# Activate scratch if available
if [[ -f "$HOME/.activate_scratch" ]]; then
  source "$HOME/.activate_scratch"
fi

# Initialize conda for batch shell
source "$HOME/miniconda3/etc/profile.d/conda.sh"

conda activate ijepa
# What happens automatically:
# 1. PROLOG: Creates /lustre/scratch/$USER/job_$JOBID
#            Copies your project files to scratch
# 2. Job runs in fast Lustre scratch (40x faster I/O)
# 3. EPILOG: Syncs results to ~/results_job_$JOBID/
#            Cleans up scratch automatically

# ===================================================================
# Job Information
# ===================================================================
echo "Job ID:    $SLURM_JOB_ID"
echo "Job Name:  $SLURM_JOB_NAME"
echo "Node:      $(hostname)"
echo "Scratch:   $SCRATCH_DIR"
echo "==================================================================="

# Set OpenMP threads
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# ===================================================================
# Your Code
# ===================================================================
python3 data_preprocess.py

# ===================================================================
# Job Complete
# ===================================================================
echo "Job finished at: $(date)"
echo "Results will be synced to: ~/results_job_$SLURM_JOB_ID/"

# EPILOG automatically:
# - Syncs all files from scratch to ~/results_job_$JOBID/
# - Creates job summary
# - Cleans up scratch
# No manual cleanup needed!