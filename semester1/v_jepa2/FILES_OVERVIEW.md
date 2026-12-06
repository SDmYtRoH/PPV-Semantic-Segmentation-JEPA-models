# V-JEPA2 Files Overview

This document explains what each important file and folder in the `v_jepa2` project is used for.

## Top-Level Files

- `README.md` - Short project entry point and setup notes.
- `environment.yml` - Conda environment definition for the V-JEPA2 pipeline.
- `config.yaml` - Main project configuration for data paths and model parameters.
- `vjepa.slurm` - SLURM job script used to launch training on the cluster.
- `train_segmentation.py` - Main training and evaluation script for V-JEPA2 segmentation.

## Data and Output Folders

- `checkpoints_v_jepa2/` - Saved checkpoints, including the best and final models.

## Source Code

### `src/video_seg/`

- `__init__.py` - Marks the package as importable.
- `config.py` - Loads configuration values and exposes them through a Python config class.
- `data_prep.py` - Data conversion and preprocessing utilities for the video pipeline.
- `datasets.py` - Dataset and dataloader definitions.
- `engine.py` - Training and validation loops.
- `evaluation.py` - Test-set evaluation utilities and metric reporting.
- `metrics.py` - Metric calculations used during validation and testing.
- `model.py` - Main segmentation model definition.
- `utils.py` - Utility functions for checkpointing, saving models, and helper logic.

## Generated Files

- `*.out` - SLURM standard output logs from training and evaluation jobs.
- `*.err` - SLURM error logs from training and evaluation jobs.

These files are generated during experiments and can be ignored when running the project for the first time.