# Weights

Not stored in git (too large).

- `vjepa2_1_vitb_dist_vitG_384.pt`: official V-JEPA 2.1 ViT-B/16 384 encoder from Meta. Put it here:
  `wget -P weights https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt`
- Trained models (decoder / probe / LoRA): Synology `synology.cit.fei.tuke.sk`, folder `/datasets/APVV_Lung/DmytroSholtys_JEPA2_1/weights/`:
  - `lus_segmentacia_LUS-022/fold0..4/best.pt` (segmentation, 9 classes; use with `splits/patient_v2_cv5_fold<k>.json`)
  - `lus_klasifikacia_LUS-024/fold0..4/best.pt` (presence classifier; same folds)
  - `brats_segmentacia_BRT-001/best.pt` (BraTS FLAIR, WT/TC/ET/RC; split `splits/brats_patient_70_15_15.json`)
