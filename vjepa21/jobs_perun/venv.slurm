#!/bin/bash
#SBATCH --job-name=zs_venv
#SBATCH --partition=cpu_short
#SBATCH --account=perun26012561
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Project venv without touching existing envs. conda on PERUN is broken (its scripts point to the
# old home /mnt/data/home/...), but the env interpreter itself works. The venv uses Python 3.11 of
# env "vjepa" and sees its torch (--system-site-packages); only timm + einops are added to the venv.
# Also removes timm/einops that setup.slurm wrongly installed into ~/.local (Python 3.9 user site).

set -euo pipefail
PROJ=/mnt/home/dmshke874/dp/zs_2026
BASE_PY=$HOME/miniconda3/envs/vjepa/bin/python3.11

echo "== cleanup of ~/.local (python3.9 user site): timm, einops"
/usr/bin/python3 -m pip uninstall -y timm einops 2>&1 | tail -3

echo "== venv"
[ -d "$PROJ/venv" ] || "$BASE_PY" -m venv --system-site-packages "$PROJ/venv"
source "$PROJ/venv/bin/activate"
python -m pip install -q --no-user timm einops 2>&1 | tail -2
python -c "import sys, torch, timm, einops; print(sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda, 'timm', timm.__version__, timm.__file__, 'einops', einops.__version__)"
echo "done $(date)"
