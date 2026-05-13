# I-JEPA (Image JEPA) Training Guide

This module implements image-based segmentation using a fine-tuned Vision Transformer backbone.

---

## Step 1: Create Virtual Environment

If you haven't already created the I-JEPA environment from the main setup guide, run:

```bash
cd jepa/i_jepa
conda env create -f environment.yaml
```

This creates the `ijepa` conda environment.

---

## Step 2: Download Pre-trained Weights

The model requires pre-trained Vision Transformer weights. 

📥 **For weight installation instructions, see:** [weights/info.md](weights/info.md)

Download and place the weights in the `weights/` directory as specified.

---

## Step 3: Run Training

Ensure you are in the `jepa/i_jepa/` directory and submit the training job:

```bash
cd jepa/i_jepa
conda activate ijepa
sbatch ijepa.slurm
```

**Expected Duration:** ~2 hours (depending on epoch count)

The actual training parameters for this experiment are defined in `ijepa.slurm`:

```bash
--lr 0.001 --batch 128 --epochs 10
```

### Job Details

The training script (`train_segmentation_brats.py`) will:
- Load BraTS data from preprocessed splits (train/valid/test)
- Initialize the model with pre-trained weights in fine-tune mode
- Train using Dice + BCE loss with batch size 128
- Save the best model based on validation loss
- Evaluate on the test set after training completes

### Output Files

Results and logs will be saved to:
- `outputs/img_seg/` — Model checkpoints and logs
- `results_job_$JOBID/` — Job results synced from scratch (SLURM)

---

## Configuration

Training parameters are defined in `config.yaml`:

```yaml
paths:
  data_dir: input

model:
  loss: 
    smooth: 0.000001
    dice_weight: 0.9
  num_workers: 16
```

Default command-line arguments:
- `--epochs 10` — Number of training epochs
- `--lr 0.001` — Learning rate
- `--batch 128` — Batch size
- `--imgsz [448, 448]` — Input image size
- `--config segmentation_configs/brisc.yaml` — Dataset configuration

For the documented experiment run, the effective values come from `ijepa.slurm`, which sets `--lr 0.001 --batch 128 --epochs 10`.

---

## Monitoring Training

Check the SLURM log file to monitor progress:

```bash
tail -f i-jepa_*.out
```

Key metrics to watch:
- **Train/Valid Loss** — Should generally decrease
- **Valid PixAcc** — Pixel-level accuracy
- **Valid mIOU** — Mean Intersection over Union

---

## Troubleshooting

- **Module not found:** Ensure the `ijepa` environment is activated
- **Out of memory:** Reduce `--batch` size or `--imgsz` dimensions
- **Weights not found:** Check `weights/` directory and `weights/info.md` for download instructions
