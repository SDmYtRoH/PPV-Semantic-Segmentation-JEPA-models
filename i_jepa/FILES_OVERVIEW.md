# I-JEPA Files Overview

This document explains what each important file and folder in the `i_jepa` project is used for.

## Top-Level Files

- `README.md` - Short project entry point and setup notes.
- `environment.yml` - Conda environment definition for the I-JEPA pipeline.
- `requirements.txt` - Python package requirements used by the project.
- `config.yaml` - Main project configuration for data paths and loss settings.
- `ijepa.slurm` - SLURM job script used to launch training on the cluster; it also sets the experiment parameters `--lr 0.001 --batch 128 --epochs 10`.
- `train_segmentation_brats.py` - Main training script for BraTS segmentation.
- `infer_seg_image.py` - Inference script for running segmentation on a single image or sample.
- `CODE_OF_CONDUCT.md` - Repository policy and collaboration guidelines.

## Configuration Folders

- `configs/` - Model or training configuration templates.
- `configs/in1k_vith16-448_ep300.yaml` - Configuration for the pretrained ViT-H/16 checkpoint setup.
- `segmentation_configs/` - Dataset-specific configuration files for segmentation experiments.
- `segmentation_configs/brisc.yaml` - Dataset configuration used for BraTS segmentation experiments.

## Data and Output Folders

- `input/` - Preprocessed data folder used by the training pipeline.
- `outputs/` - Training outputs, predictions, and saved artifacts.
- `weights/` - Directory for pretrained weights required by the model.

## Source Code

### `src/img_seg/`

- `__init__.py` - Marks the package as importable.
- `config.py` - Loads configuration values and exposes them through a Python config class.
- `data_prep.py` - Dataset splitting and preprocessing helpers.
- `datasets_brats.py` - Dataset and dataloader definitions for BraTS data.
- `engine.py` - Training and validation loops.
- `evaluation.py` - Test-set evaluation utilities and metric reporting.
- `losses.py` - Loss functions, including Dice + BCE loss.
- `metrics.py` - Metric calculations used during validation and testing.
- `model.py` - Main segmentation model definition.
- `utils.py` - Utility functions for checkpointing, saving models, and helper logic.

### `src/models/`

- `vision_transformer.py` - Vision Transformer backbone implementation used by the model.

### `src/masks/`

- `utils.py` - Helper functions for mask processing and related utilities.

### `src/utils/`

- `tensors.py` - Tensor utility helpers used by the training and preprocessing code.

## Generated Files

- `*.out` - SLURM standard output logs from training and evaluation jobs.
- `*.err` - SLURM error logs from training and evaluation jobs.

These files are generated during experiments and can be ignored when running the project for the first time.