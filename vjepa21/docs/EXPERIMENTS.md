# Experiments

Single source of truth for all experiments. One section per task; one row per experiment.
Details (data, model, all hyperparameters, per-class results, server paths) are in the linked `.txt` files.
How to add an entry: see `CLAUDE.md` → "Experiment log" and the template in `experiments/README.md`.

Tasks:
- [LUS: lung ultrasound segmentation](#lus-lung-ultrasound-segmentation)
- [BRT: brain tumour segmentation (BraTS, FLAIR)](#brt-brain-tumour-segmentation-brats-flair)

---

## LUS: lung ultrasound segmentation

**Goal:** segment lung ultrasound structures and signs in video frames; later target: pneumonia and pneumothorax.
**Data:** APVV_Lung revision_8: 344 videos, 247 with polygon masks (8286 annotated frames, ~every 10th frame), 97 unlabeled.
9 classes: lung, liver, spleen, aline, bline, lungslidingpresent, lungslidingabsent, pleural_effusion, lung_atelectasis
(effusion and atelectasis exist in only 4 measurements each). Devices: Hitachi, Sonoscape, Lumify, old dataset.
**Split:** `splits/measurement_70_15_15.json`, by measurement (session), stratified: train 5778 frames / 170 videos / 63 measurements,
val 1250 / 35 / 15, test 1258 / 42 / 19.
**Data v2 (from LUS-012 on, 2026-10-24):** `frames_label_v2.csv` = the CSV above + 1,729 polygons recovered from CVAT
tracks that the original export dropped (`scripts/recover_cvat_tracks.py`; +31 videos, 854 frames; effusion 112 → 385
frames, atelectasis 111 → 380). Split `splits/patient_v2_70_15_15.json`: groups = sessions merged by the subject
number in the file name (closest thing to a patient id, see `data/DATA.md` §5), every class in ≥ 2 groups of val and test:
train 6350 frames / 204 videos, val 1410 / 41, test 1373 / 33. **Scores on v2 are not comparable with LUS-001…011**
(different data and test set); compare within v2 only.
**Common setup:** V-JEPA 2.1 ViT-B/16 384 px (official weights, `ema_encoder`); crop of the ultrasound area → 384×384;
output = 9 sigmoid channels; loss BCE + soft Dice; AdamW (wd 1e-4) + OneCycleLR; bf16; horizontal flip;
model selection by val macro Dice. **Metric:** macro Dice (pixel Dice per class over the whole set, mean over 9 classes).
**Stages:** stage 1 = frozen encoder, train decoder only; stage 2 (LP-FT) = start from the stage 1 decoder, unfreeze the last K encoder blocks with lower lr.

| ID | Date | What was tested | Model / decoder | Key settings | Val Dice | **Test Dice** | Details |
|---|---|---|---|---|---|---|---|
| LUS-001 | 2026-10-18 | Linear probe, single frame | ViT-B frozen / linear (last layer) | 15 ep, bs 8, lr 1e-3; DGX A100 | 0.394 | 0.300 | [txt](experiments/lus_segmentation/LUS-001.txt) |
| LUS-002 | 2026-10-18 | Linear probe, clip 16 frames | ViT-B frozen / linear (last layer) | 15 ep, bs 8, lr 1e-3; DGX | 0.430 | 0.319 | [txt](experiments/lus_segmentation/LUS-002.txt) |
| LUS-003 | 2026-10-18 | DPT decoder, single frame | ViT-B frozen / DPT-lite (layers 2,5,8,11) | 15 ep, bs 8, lr 1e-3; DGX | 0.451 | 0.348 | [txt](experiments/lus_segmentation/LUS-003.txt) |
| LUS-004 | 2026-10-18 | DPT decoder, clip 16 (stage 1 baseline) | ViT-B frozen / DPT-lite | 15 ep, bs 8, lr 1e-3; DGX | 0.467 | 0.387 | [txt](experiments/lus_segmentation/LUS-004.txt) |
| LUS-005 | 2026-10-18 | Linear probes on cached features, single frame (4 runs: last vs 4 layers × lr 1e-3/5e-3) | ViT-B frozen / linear | 30 ep, bs 32; DGX | 0.391 | 0.333 | [txt](experiments/lus_segmentation/LUS-005.txt) |
| LUS-006 | 2026-10-18 | Cached sweep clip 16 + cached DPT single frame | — | **cancelled:** DGX slurmctld crash | — | — | [txt](experiments/lus_segmentation/LUS-006.txt) |
| LUS-007 | 2026-10-18 | Stage 2, clip 16, K=2 blocks unfrozen (init LUS-004) | ViT-B last 2 blocks / DPT-lite | 15 ep, lr dec 1e-4 / enc 1e-5; PERUN H200 | 0.471 | 0.392 | [txt](experiments/lus_segmentation/LUS-007.txt) |
| LUS-008 | 2026-10-18 | Stage 2, clip 16, K=4 blocks unfrozen (init LUS-004) | ViT-B last 4 blocks / DPT-lite | 15 ep, lr dec 1e-4 / enc 1e-5; PERUN | 0.488 | 0.394 | [txt](experiments/lus_segmentation/LUS-008.txt) |
| **LUS-009** | 2026-10-18 | **DPT, clip 32 frames, stage 1** | ViT-B frozen / DPT-lite | 15 ep, bs 8, lr 1e-3; PERUN | 0.472 | **0.417** | [txt](experiments/lus_segmentation/LUS-009.txt) |
| LUS-010 | 2026-10-18 | Stage 2, clip 32, K=4, lower lr (init LUS-009) | ViT-B last 4 blocks / DPT-lite | 6 ep, lr dec 5e-5 / enc 3e-6; PERUN | 0.482 | 0.404 | [txt](experiments/lus_segmentation/LUS-010.txt) |
| LUS-011 | 2026-10-24 | DPT, clip 64 frames, stage 1 (old data) | ViT-B frozen / DPT-lite | 15 ep, bs 8, lr 1e-3; PERUN, 8 min/epoch | 0.491 | 0.391 | [txt](experiments/lus_segmentation/LUS-011.txt) |
| *data v2 ↓* | | *recovered CVAT tracks + patient-level split; not comparable with rows above* | | | | | |
| LUS-012 | 2026-10-24 | **v2 baseline**: LUS-009 setup on data v2 | ViT-B frozen / DPT-lite | clip 32, 15 ep, bs 8, lr 1e-3; PERUN | 0.516 | 0.409 | [txt](experiments/lus_segmentation/LUS-012.txt) |
| LUS-013 | 2026-10-24 | v2 + loss on all annotated frames in the clip (`--extra_targets 2`) | ViT-B frozen / DPT-lite | as LUS-012; PERUN | 0.511 | 0.413 | [txt](experiments/lus_segmentation/LUS-013.txt) |
| LUS-014 | 2026-10-24 | v2 + ultrasound augmentation (crop scale/shift, brightness/contrast/gamma per clip) | ViT-B frozen / DPT-lite | as LUS-012 + `--aug`; PERUN | 0.550 | 0.414 | [txt](experiments/lus_segmentation/LUS-014.txt) |

| LUS-015 | 2026-10-25 | v2 + ViT-L encoder (frozen) | ViT-L frozen / DPT-lite (layers 5,11,17,23) | as LUS-012, `--encoder vitl`; PERUN, 8 min/epoch | 0.510 | 0.413 | [txt](experiments/lus_segmentation/LUS-015.txt) |
| LUS-016 | 2026-10-25 | v2 + LoRA rank 8 on all encoder blocks | ViT-B + LoRA (qkv, proj) / DPT-lite | as LUS-012, LoRA lr 1e-4; PERUN, 8 min/epoch | **0.559** | 0.408 | [txt](experiments/lus_segmentation/LUS-016.txt) |
| LUS-017 | 2026-10-25 | LUS-012 repeated with seed 1 (noise estimate) | ViT-B frozen / DPT-lite | as LUS-012, `--seed 1`; PERUN | 0.513 | 0.398 | [txt](experiments/lus_segmentation/LUS-017.txt) |
| LUS-018 | 2026-10-25 | v2 + aug + input 448 px (vs LUS-014) | ViT-B frozen / DPT-lite | as LUS-014, `--img_size 448`; PERUN | 0.556 | 0.414 | [txt](experiments/lus_segmentation/LUS-018.txt) |
| LUS-019 | 2026-10-25 | v2 + aug + LoRA rank 8 (single split) | ViT-B + LoRA / DPT-lite | `--aug --lora_rank 8 --backbone_lr 1e-4`; PERUN | 0.564 | 0.445 | [txt](experiments/lus_segmentation/LUS-019.txt) |
| *5-fold CV ↓* | | *patient-level 5-fold CV (`splits/patient_v2_cv5_fold<k>.json`), mean ± sd over folds; use these for conclusions* | | | | | |
| **LUS-020** | 2026-10-25 | **CV: v2 baseline** (LUS-012 setup) | ViT-B frozen / DPT-lite | clip 32, 15 ep, lr 1e-3; 5 jobs PERUN | 0.488 ± 0.041 | **0.478 ± 0.046** | [txt](experiments/lus_segmentation/LUS-020.txt) |
| **LUS-021** | 2026-10-25 | **CV: + aug** | ViT-B frozen / DPT-lite | + `--aug` | 0.510 ± 0.044 | **0.485 ± 0.038** | [txt](experiments/lus_segmentation/LUS-021.txt) |
| **LUS-022** | 2026-10-25 | **CV: + aug + LoRA rank 8** | ViT-B + LoRA / DPT-lite | + `--aug --lora_rank 8 --backbone_lr 1e-4` | 0.511 ± 0.032 | **0.488 ± 0.038** | [txt](experiments/lus_segmentation/LUS-022.txt) |
| *presence classification ↓* | | *is the class on the frame? CV test folds pooled; metric = AUC / sensitivity / specificity* | | | | | |
| LUS-023 | 2026-11-01 | Presence from LUS-022 masks: predicted area > threshold (Youden J on val per fold) | LUS-022 models | no training; `vjepa_seg/presence_eval.py` + `scripts/presence_analysis.py` | – | sliding present AUC 0.897 (sens 0.90 / spec 0.80), absent AUC 0.829 (0.70 / 0.90); 4-way sliding acc 0.761 | [txt](experiments/lus_segmentation/LUS-023.txt) |
| LUS-024 | 2026-11-01 | Dedicated presence classifier (attentive probe on frozen encoder, 4 layers), 5-fold CV, Youden on val | V-JEPA 2.1 B frozen + attentive probe | BCE, AdamW 5e-4, 15 ep, `--aug`, clip 32; `vjepa_seg/train_cls.py` | val macro AUC 0.939–0.972 | sliding present AUC 0.913 (0.93 / 0.81), absent AUC 0.886 (0.66 / 0.88); 4-way acc 0.778 (0.814 at fixed 0.5) | [txt](experiments/lus_segmentation/LUS-024.txt) |

**Current best:** on data v2 under 5-fold CV: LUS-022 aug + LoRA, test 0.488 ± 0.038, practically equal to
LUS-021 aug (0.485 ± 0.038, half the training time); baseline LUS-020 0.478 ± 0.046. Old data: LUS-009 (0.417).
**Findings so far:**
- DPT > linear; video clip > single frame; 32 > 16 frames (mostly A-lines); 64 frames no better than 32 (LUS-011).
- Unfreezing encoder blocks (stage 2) overfits; LoRA does not (LUS-016, best v2 val).
- Data v2: recovered CVAT tracks fixed effusion/atelectasis (test 0.77 / 0.36 instead of ~0.27 / 0.00).
- Seed noise on the v2 split: ±0.003 val, ±0.01 test (LUS-012 vs LUS-017).
- Helps on val (above noise): ultrasound augmentation (+0.035), LoRA (+0.043). No gain: multi-frame loss, ViT-L frozen,
  448 px.
- 5-fold CV (LUS-020..022): aug improves val in all folds (+0.022, significant) but test only +0.007 (n.s.);
  aug + LoRA test +0.010 vs baseline (n.s.), LoRA adds ~0 on top of aug. Fold-to-fold sd ≈ 0.04 ≫ effects of these
  tweaks: the model plateaus at ~0.48–0.49 macro Dice. The single-split gain of LUS-019 (+0.036) did not replicate.
- The single v2 test split cannot rank configurations (8 subject groups; all runs 0.40–0.41). A-lines fail on test (Dice 0.04) because
  all Sonoscape A-lines belong to one subject, who is in test: a cross-device gap. Final numbers need patient-level k-fold CV.

**Visualisations:** out-of-fold LUS-022 predictions on 18 whole test videos (2 per class), MP4 overlays + local HTML
viewer: `vjepa_seg/visualize.py`, `jobs_perun/visualize.slurm` (PERUN job 131632, 6 min); local copy
`outputs/perun/vis_lus022_131632/` (`mp4/`, `viewer/index.html`, `summary.json` with per-video Dice).

**Open next steps:** report CV numbers (LUS-020..022) in the thesis; class-balanced sampling /
Focal-Tversky loss; per-class thresholds; continued V-JEPA pretraining on all videos (exclude the 6 Lumify_001 duplicates);
patient IDs from the data owner; data for consolidation (pneumonia) and pneumothorax labels.

---

## BRT: brain tumour segmentation (BraTS, FLAIR)

**Goal:** segment glioma on brain MRI with the best LUS setup (V-JEPA 2.1 ViT-B + LoRA + DPT-lite), axial slices as
"video" frames. **Data:** BraTS 2024 adult glioma post-treatment, 1,145 FLAIR scans of 518 patients, 182×218×182 at
1 mm; see `data/BraTS/DATA.md`. **Split:** `splits/brats_patient_70_15_15.json` (by patient; the old split leaked
214 patients): train 803 / val 172 / test 170 cases. **Targets:** WT (labels 1+2+3), TC (1+3), ET (3), RC (resection
cavity, 4) as sigmoid channels; ANY = label > 0 (the target of the earlier I-JEPA / V-JEPA 2 runs).
**Metric:** per-case 3D Dice averaged over cases (empty GT and empty prediction = 1), model selection by the mean of
WT/TC/ET on val. **Code:** `brats_seg/`, jobs `jobs_perun/brats_*.slurm`.

| ID | Date | What was tested | Model / decoder | Key settings | Val Dice (WT / TC / ET) | **Test Dice (WT / TC / ET)** | Details |
|---|---|---|---|---|---|---|---|
| BRT-001 | 2026-11-01 | Best LUS setup on BraTS FLAIR, slices as video frames, patient split | V-JEPA 2.1 B + LoRA 8 + DPT-lite | BCE+Dice, AdamW 1e-3/1e-4, 15 ep, clip 32, aug | 0.818 / 0.440 / 0.432 (RC 0.524, ANY 0.859) | **0.836 / 0.381 / 0.351** (RC 0.551, ANY 0.868) | [txt](experiments/brain_mri/BRT-001.txt) |
