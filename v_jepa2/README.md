# V-JEPA2 (Video JEPA) Training Guide

This module implements video-based segmentation using a frozen Vision Transformer backbone from Hugging Face.

---

## Step 1: Create Virtual Environment

If you haven't already created the V-JEPA2 environment from the main setup guide, run:

```bash
cd jepa/v_jepa2
conda env create -f environment.yaml
```

This creates the `vjepa` conda environment.

---

## Step 2: Run Training

Ensure you are in the `jepa/v_jepa2/` directory and submit the training job:

```bash
sbatch vjepa.slurm
```

**Expected Duration:** ~10 hours (for 15 epochs, depending on GPU)

### Job Details

The training script (`train_segmentation.py`) will:
- Load BraTS data from preprocessed splits (train/valid/test)
- Initialize the backbone model from Hugging Face (`facebook/vjepa2-vitl-fpc64-256`) with frozen weights
- Train using Dice + BCE loss with batch size 8
- Perform validation after each epoch and save the best model
- Automatically evaluate on the test set after training completes

### Output Files

Results and logs will be saved to:
- `checkpoints_v_jepa2/` — Model checkpoints and best model
- `results_job_$JOBID/` — Job results synced from scratch (SLURM)

---

## Configuration

Training parameters are defined in `config.yaml`:

```yaml
paths:
  data_dir: data
  output_dir: checkpoints_v_jepa2
  unsorted_data_dir: data/filtered_dataset
  csv_path: data/dataset_splits.csv

model:
  batch_size: 8
  num_epochs: 15
  learning_rate: 0.0001
  weight_decay: 0.0001
  img_size: [256, 256]
  chunk_size: 64
  stride: 16
  patch_size: 16
  number_of_slices_per_measurement: 182
  all_classes: ['background', 'tumor']
  dice_weight: 0.9
  bce_weight: 0.1
  model_name_from_hugging_face: facebook/vjepa2-vitl-fpc64-256
```

---

## Model Architecture

The model consists of:
- **Backbone:** Vision Transformer Large (ViT-L) from Hugging Face (frozen)
- **Decoder:** Custom segmentation head
- **Classes:** Binary segmentation (background, tumor)
- **Input Size:** 64 × 3 × 256 × 256
- **Output:** Segmentation maps with 2 classes

---

## Metrics & Evaluation

The model is evaluated on two levels:

1. **Pixel-Level Metrics:** Frame-by-frame pixel-wise accuracy
   - Precision, Recall, F1, Dice score

2. **Frame-Level Metrics:** Aggregate accuracy across all frames
   - Determines if tumors are correctly detected at measurement level

---


Key metrics to watch:
- **Valid Loss** 
- **F1 Score** 
- **Dice Score** 
- **Recall** 
- **Precision** 

---

## Troubleshooting

- **Module not found:** Ensure the `vjepa` environment is activated
- **Out of memory:** Reduce `batch_size` in `config.yaml`
- **Hugging Face model download fails:** Check internet connection; model will be cached locally after first download
- **Data not found:** Ensure preprocessing step (Step 4 from main guide) was completed
