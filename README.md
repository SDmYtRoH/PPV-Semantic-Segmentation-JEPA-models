# JEPA Segmentation Project Setup Guide

This guide will help you set up and run the JEPA segmentation pipeline. The archive contains only source code; all weights and data must be downloaded according to the instructions below.

## Project Structure

```
jepa/
├── data/                    # Dataset directory (will be populated)
├── i_jepa/                  # Image JEPA segmentation module
├── v_jepa2/                 # Video JEPA segmentation module
├── job.slurm                # Data preprocessing job script
├── data_preprocess.py
└── README.md
```

---

## Step 1: Download Datasets

Download the dataset from the following link and place it in the `jepa/data/` directory:

📥 **Download Link:** [https://gofile.me/7gWos/8wd2Z3oin](https://gofile.me/7gWos/8wd2Z3oin)

After downloading, ensure the archive is in `jepa/data/`.

---

## Step 2: Extract Datasets

Navigate to the data directory and extract the dataset:

```bash
cd jepa/data
unzip filtered_dataset.zip
```

The extraction will populate the `filtered_dataset/` folder with BraTS data samples.

---

## Step 3: Create Virtual Environments

Create separate conda environments for each module.

### For I-JEPA:

```bash
cd jepa/i_jepa
conda env create -f environment.yaml
```

This creates an environment named `ijepa`.

### For V-JEPA2:

```bash
cd jepa/v_jepa2
conda env create -f environment.yaml
```

This creates an environment named `vjepa`.

---

## Step 4: Dataset Preprocessing

The dataset must be preprocessed before training. This step prepares data for both V-JEPA and I-JEPA modules.

Navigate to the `jepa/` directory and run the preprocessing job:

```bash
cd jepa
sbatch job.slurm
```

**Expected Duration:** 30–40 minutes

This script processes the dataset and creates train/valid/test splits.

---

## Step 5: Run Training Modules

After preprocessing, choose your training module:

- **[I-JEPA Training Instructions](i_jepa/README.md)** — For image-based segmentation
- **[V-JEPA2 Training Instructions](v_jepa2/README.md)** — For video-based segmentation

---

## Troubleshooting

- **Environment creation fails:** Ensure you have `conda` installed and updated.
- **Job submission fails:** Check if you have access to a SLURM cluster or modify scripts for local execution.
- **Dataset extraction fails:** Verify the downloaded file is not corrupted.