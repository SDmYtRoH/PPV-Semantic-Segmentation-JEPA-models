# BraTS data (brain tumour task)

## Source and files

- `filtered_dataset.zip` (8.2 GB, university storage; also on PERUN in
  `/mnt/project/perun26012561/zs_2026/brats/`): `filtered_dataset/<case>/<case>-t2f.nii.gz` (FLAIR) and
  `<case>-seg.nii.gz`, 1,145 cases. Only the FLAIR modality is used (as in the earlier I-JEPA / V-JEPA 2 project).
- `training_data1_v2_filtered_t2f.zip`: the same 1,145 FLAIR files (identical names and sizes) **without** the
  segmentation masks. Not needed.
- `dataset_splits.csv` (from the earlier project, `;`-separated): case id, site, scanner, age, sex, glioma type and
  an old split.
- `cases.json`: per case brain / tumour slice ranges and voxel counts per label (written by `brats_seg/prepare.py`).

## Content

- Case id `BraTS-GLI-<patient>-<timepoint>`, e.g. `BraTS-GLI-00005-100` and `-101` = the same patient, two scans.
  1,145 cases from **518 patients** (1-10 scans per patient). This is the **BraTS 2024 adult glioma post-treatment**
  data: most scans are after surgery.
- Volumes are 182 x 218 x 182 at 1 mm (MNI-like space, not the classic 240 x 240 x 155), skull-stripped
  (background = 0). Axial slices along the last axis.
- Labels: 1 NETC (non-enhancing tumour core), 2 SNFH (surrounding FLAIR hyperintensity / oedema), 3 ET (enhancing
  tumour), 4 RC (resection cavity). Cases with label 1 / 2 / 3 / 4: 482 / 1,145 / 840 / 970.
- Glioma type: glioblastoma 671, astrocytoma 244, oligodendroglioma 230. Sites: Duke 453, UCSF 418, UCSD 159,
  Missouri 84, Indiana 31.

## Known issues

- The old split in `dataset_splits.csv` is by case, not by patient: 214 of 518 patients are in two or three subsets
  (leak). New patient-level split: `splits/brats_patient_70_15_15.json` (`brats_seg/make_split.py`, stratified by
  glioma type and site): train 803 cases / 332 patients, val 172 / 94, test 170 / 92.
- The earlier projects used `seg > 0` as "tumour", which includes the resection cavity (label 4). The new code
  predicts the standard BraTS regions WT (1+2+3), TC (1+3), ET (3) and RC (4) separately and also reports
  ANY = label > 0 for comparison.

## Preprocessed arrays (PERUN scratch)

`/mnt/scratch/dmshke874/zs_2026/brats/{img,seg}/<case>.npy`, uint8 (Z, H, W) = (182, 182, 218). FLAIR is scaled per
case from the 0.5-99.5 percentile of brain voxels to 1-255 (background 0). Scratch is purged 60 days after last
access; recreate with `jobs_perun/brats_prepare.slurm`.
