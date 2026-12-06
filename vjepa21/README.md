# V-JEPA 2.1 for medical video / volume segmentation and classification

Code of the second semester of the diploma project. The frozen V-JEPA 2.1 ViT-B/16 (384 px) video encoder is used for:

| Task | Data | Code | Best experiment |
|---|---|---|---|
| Lung ultrasound segmentation, 9 classes | APVV_Lung `revision_8.zip` (+ recovered CVAT tracks) | `vjepa_seg/train_seg.py` | LUS-022: LoRA 8 + DPT-lite, 5-fold patient CV, macro Dice 0.488 ± 0.038 |
| Lung ultrasound presence classification ("is class X on the frame?") | same | `vjepa_seg/train_cls.py` | LUS-024: attentive probe, lung sliding 4-way accuracy 0.814 |
| Brain tumour segmentation (WT / TC / ET / RC) | BraTS 2024 post-treatment glioma, FLAIR | `brats_seg/train.py` | BRT-001: test Dice WT 0.836 / TC 0.381 / ET 0.351 / RC 0.551 |

Results for lung ultrasound (Slovak): [docs/LUS_vysledky_SK.md](docs/LUS_vysledky_SK.md).
All experiments with settings and results: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Layout

```
vjepa21/
├── vjepa_seg/          lung ultrasound: data loading, model (encoder + LoRA, DPT-lite, attentive probe), training,
│                       metrics, evaluate_lus.py (quick test of trained weights), visualize.py + viewer.html
├── brats_seg/          BraTS: prepare.py (NIfTI -> uint8 arrays), make_split.py, train.py, confusion.py, visualize.py
├── scripts/            recover_cvat_tracks.py (data v2), export_splits_csv.py, presence_analysis.py,
│                       presence_figures.py, cv_summary.py, analyze_data.py
├── splits/             lus_cv5_folds.csv, brats_patient_split.csv (readable tables) + the json files the code reads
├── jobs_perun/         SLURM jobs used on PERUN (H200); set PROJ / DATA at the top to your paths
├── jobs_dgx/           early SLURM jobs on DGX (A100)
├── docs/               results (SK), experiment log, data descriptions, literature notes
└── weights/            README: where the encoder and trained weights are
```

## Setup

```bash
cd vjepa21
git clone https://github.com/facebookresearch/vjepa2.git third_party/vjepa2   # model definition (hub backbones)
pip install -r requirements.txt
wget -P weights https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt
```

The code was run with the vjepa2 repository at commit `204698b`.

## Lung ultrasound data

1. Unzip `revision_8.zip` to `<DATA>`. Two video folders inside `video_frames/` and `video_masks/` are zipped once more;
   unzip them in place (`unzip -n <zip> -d video_frames/`), see `docs/DATA_lung_ultrasound.md` §1.1.
2. Recover the annotations stored as CVAT tracks (writes `frames_label_v2.csv` and `video_masks_tracks/`,
   changes nothing existing):
   `python scripts/recover_cvat_tracks.py --root <DATA>`
3. Splits: `splits/patient_v2_cv5_fold<k>.json` = CV run k (train / val / test per video);
   the same as a table: `splits/lus_cv5_folds.csv` (columns `run0`–`run4`).

## Quick test of trained weights

```bash
python -m vjepa_seg.evaluate_lus --data_root <DATA> --csv <DATA>/frames_label_v2.csv \
    --vjepa_repo third_party/vjepa2 --encoder_ckpt weights/vjepa2_1_vitb_dist_vitG_384.pt \
    --split_json splits/patient_v2_cv5_fold0.json \
    --seg_ckpt <weights>/lus_segmentacia_LUS-022/fold0/best.pt \
    --cls_ckpt <weights>/lus_klasifikacia_LUS-024/fold0/best.pt --limit 32
```

Prints Dice per class, presence accuracy / sensitivity / specificity per class and the lung sliding confusion matrix
(present / absent / lung point / none) for both models. Without `--limit` the whole test fold is evaluated (GPU advised).

## Training (as in the experiments)

```bash
# segmentation, CV run k (LUS-022)
python -m vjepa_seg.train_seg --data_root <DATA> --csv <DATA>/frames_label_v2.csv \
    --split_json splits/patient_v2_cv5_fold0.json --vjepa_repo third_party/vjepa2 \
    --ckpt weights/vjepa2_1_vitb_dist_vitG_384.pt --out_dir runs/seg_f0 \
    --decoder dpt --clip_len 32 --epochs 15 --batch_size 8 --lr 1e-3 --aug --lora_rank 8 --backbone_lr 1e-4
# presence classifier, CV run k (LUS-024)
python -m vjepa_seg.train_cls --data_root <DATA> --csv <DATA>/frames_label_v2.csv \
    --split_json splits/patient_v2_cv5_fold0.json --vjepa_repo third_party/vjepa2 \
    --ckpt weights/vjepa2_1_vitb_dist_vitG_384.pt --out_dir runs/cls_f0 --aug
```

The exact commands used on PERUN are in `jobs_perun/train_v2.slurm` and `jobs_perun/train_cls.slurm`;
BraTS: `jobs_perun/brats_prepare.slurm`, `jobs_perun/brats_train.slurm`.
