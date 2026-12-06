# APVV_Lung revision_8: data reference

Reference for the lung ultrasound (LUS) dataset in `data/APVV_Lung/revision_8/` (32 GB, ~279k files;
source archive `data/archives/revision_8.zip`, 30.4 GiB). Read this file instead of re-exploring the files.

- All numbers below come from `scripts/analyze_data.py` (run 2026-10-24). It is read-only: metadata, PNG headers
  and the pixels of the binary mask PNGs only. No ultrasound frame was viewed.
- Re-run (about 15 s; the system `python3` has no numpy/PIL/pandas, so use an existing conda interpreter):
  `/opt/homebrew/Caskroom/miniconda/base/envs/rehapiano/bin/python3 -I scripts/analyze_data.py --out <scratch>/data_report.json > <scratch>/report.txt`
- **unverified** = inferred from names or structure, not confirmed by the data owner.
- The data is medical. Do not view frames, and do not upload anything to external services.

---

## 0. TL;DR (the facts most likely to matter)

| Fact | Number |
|---|---|
| Videos (`video_frames/<video>/`) | **344**, 122,260 frames in total (all extracted as PNG) |
| Videos with polygon masks in the CSV | **247** (8,286 annotated frames with the 9 training classes; 8,295 frames incl. point-only frames) |
| Videos without CSV masks | **97** (38,531 frames), **but 31 of them do have CVAT annotations** (see §4.1) |
| Videos with no annotation at all | **66** (31,036 frames): 34 Lumify + 32 Sonoscape |
| Annotation density | mostly every 10th frame (7,031 of 8,039 gaps between annotated frames are exactly 10) |
| Polygons (9 classes) | 12,964 (+105 `points` rows that training ignores) |
| Devices | Lumify 153 videos, Sonoscape 58, Hitachi 83, old dataset 47, unknown 3 |
| Patient ID | **none in the data**. Only measurement/session and a likely subject number can be parsed from names (§5) |

Things that **contradict or refine** the earlier summary in `EXPERIMENTS.md`:

1. **The CSV export dropped all CVAT *tracks*.** 31 "unlabeled" videos (849 frames) have polygons stored as CVAT tracks
   in `cvat_project_raw_unzip/`. They are missing from every CSV and from `video_masks/`. They include **13 more
   videos each of pleural_effusion (257 frames) and lung_atelectasis (270 frames)**. With them, effusion and
   atelectasis would go from 5 videos / 4 measurements to 18 videos / ~17 measurements.
2. **6 Lumify videos exist twice**, byte-identical, under two names (`001_image_<id>.mp4` and
   `Lumify_001_2021-09-28_14_55_image_<id>.mp4`). Only the `001_image_*` copy is labeled. This matters for self-supervised
   pretraining on "unlabeled" video: 5 of the duplicates are in the val split.
3. **The current split is by session, not by patient.** At least 5 likely subjects appear in more than one subset
   (`pacient 10` train/test; subjects 001, 002, 008 train/val; 003 test/train). See §5.
4. `config.json` maps **"USG - Vypotky vpravo" (effusion right) to `effusion_left`** (a copy-paste bug), and spells
   the lung point class as `lung_poing`.
5. The `lungslidingpresent` / `lungslidingabsent` polygons are thin strips along the pleural line (median 0.8–1.1 % of
   the crop). In practice they are a pleural-line segmentation with a sliding attribute. The
   `pleura_segmentation/` folder uses exactly the 152 videos that have `lungslidingpresent` polygons.

---

## 1. Directory tree

```
revision_8/
├── config.json                          CVAT folder name (Slovak) -> project class (14 entries)
├── frames_label_full.csv                1 row per annotated frame (8,295 rows) + per-frame class flags
├── frames_label_full_with_mask_path.csv same frames, every row duplicated (16,590 rows); despite the name, no mask path
├── frames_label_full_final_all.csv      1 row per polygon/point (13,069 rows) = frame info + polygon + mask path. USED FOR TRAINING
├── polygons.csv                         the same 13,069 polygons without frame info (re-generated polygon_id)
├── frames.pkl                           pandas DataFrame, 1 row per frame of ALL 344 videos (122,260), incl. usg_area
├── polygon.pkl                          pandas DataFrame, the same 13,069 polygons (ids as in final_all)
├── video.pkl                            pandas DataFrame, 1 row per video (344): resolution, fps, length, CVAT folder/task, status
├── video_frames/<video>/frame_<N>.png   all frames, 8-bit grayscale PNG, N = 0..len-1 (contiguous)    14.9 GB, 122,260 files
│   ├── x220724--071042_20220724_Adult-_Abd-U_0007.AVI.zip   zipped copy of that video dir (300 frames)
│   └── x220819--070303_20220819_MSK_0006s.AVI.zip           zipped copy (300 frames)
├── video_masks/<video>/frame_<N>_<label>_<polygon_id>.png   one binary mask (0/255) per polygon, full frame size  14.5 MB, 13,069 files
│   └── (the same 2 .zip files)
├── cropped/
│   ├── video_frames/<video>/frame_<N>.png   per-frame crop of the scan area, all 122,260 frames      11.6 GB
│   └── video_masks/<video>/...png           the 13,069 masks cropped the same way
├── cvat_project_raw_unzip/<CVAT folder>/task_<NNN>/   raw CVAT export (362 tasks), incl. the ORIGINAL videos   5.2 GB
│   ├── task.json          task name (= video name), label set, frame range, status
│   ├── annotations.json   shapes + tracks (CVAT 1.x format)
│   └── data/<sub>/<original .mp4/.AVI>, data/manifest.jsonl (resolution, length, keyframe checksums)
├── ablines/                     A-line/B-line VIDEO classification experiment (10 folds), see §4.3
│   ├── AAAAAAA/video/fold_0..9.json, AAAAAAA/frame/ (empty), AAAAAAA/df_frames_full.csv
│   ├── AAAAAAB/... (same layout)
│   ├── full_filtered_videos_and_frames.json   per-video label + list of labeled frames
│   └── t                        same entries as full_filtered_videos_and_frames.json, different order (scratch copy)
├── pleura_segmentation/all_probes_01/video/fold_0..9.json, frame/ (empty), df_frames_full.csv   see §4.4
├── mmode/sliding_metafile.json  video-level lung sliding class + frame interval for 247 videos, see §4.2
└── generated_data/              synthetic GAN images (not real patients), see §4.6
    ├── a_pix2pix_1/  images/image_N.png + masks/mask_N.png (1000+1000) + csv + 2 json
    ├── a_wsgan_1/    same layout (1000+1000)
    └── a_1_2_2024/   300 PNGs FakeMask-*.png
```

`df_frames_full.csv` in `ablines/*` and `pleura_segmentation/*` is byte-identical to `frames_label_full.csv`, with an
extra index column. The `frame/` subfolders are empty.

### 1.1 The two zips inside `video_frames/` and `video_masks/`
Both zips contain the folder `<video>/` with `frame_*.png` (301 entries = dir + 300 frames) or masks
(63 and 32 entries). **On the Mac they are already unpacked:** the sibling directories exist with 300 frames and 62/31
masks. They probably came zipped in the archive because of their size (unverified). On a fresh copy (server) run
`unzip -n <zip> -d video_frames/` (and the same for `video_masks/`) **inside a SLURM job**. Check that the directories
exist before training. `vjepa_seg/data.py` silently skips CSV rows whose files are missing.

### 1.2 Naming conventions
| Thing | Pattern | Example |
|---|---|---|
| Video dir (`name_cvat`) | original file name incl. extension (spaces and commas occur) | `pacient 5b x220720--112808_20220720_MSK_0003.AVI`, `x220721--163319_20220721_MSK_0002 AB,s.AVI` |
| Frame | `frame_<N>.png`, N 0-based, **not zero-padded** | `frame_520.png` |
| Mask | `frame_<N>_<label>_<polygon_id>.png`, polygon_id = 8 random chars | `frame_0_lungslidingpresent_S3HCBP5K.png` |
| Hitachi | `x<YYMMDD>--<HHMMSS>_<YYYYMMDD>_<preset>_<NNNN>[<suffix>].AVI`, optionally prefixed `pacient <K><letter> ` or `<K><letter> ` | `8c x220722--101032_20220722_MSK_0002.AVI` |
| Sonoscape | `Sonoscape_2021-09_2021-10-18_<NNN>_<YYYYMMDD>_<HHMMSS>_<counter>.avi` | NNN = subject number (unverified) |
| Lumify | `<NNN>_image_<id>.mp4`, `Lumify_<NNN>_<date>_<time>_image_<id>.mp4`, `x_image_<id>.mp4`, `image_<id>.mp4`, `026b_image_...` | `<id>` = Lumify export id |
| Old dataset | `Old_dataset_LSA_<k>` (lung sliding absent, 19) / `Old_dataset_LSP_<k>` (present, 28) | |
| Unknown device | `008_20211006_170229_66.avi`, `014 2021-10-18_125058_159.avi`, `x_20180621_161347_1853 LPNO LUNG POINT.avi` | 640×480 like Sonoscape (unverified) |

All file and folder names are plain ASCII (0 non-ASCII paths). Slovak folder names have no diacritics, but they
contain spaces, dots, parentheses and inconsistent case (`Bez znakov konvex vlavo` vs `bez znakov konvex vpravo`).
Always quote paths in shell/SLURM scripts.

---

## 2. Tables (CSV / pickles)

### 2.1 Which file is which
| File | Rows | Unit | Notes |
|---|---|---|---|
| `frames_label_full.csv` | 8,295 | annotated frame | 247 videos. Flags = set of labels on the frame (equal to the polygon labels in final_all for 8,295/8,295 frames) |
| `frames_label_full_with_mask_path.csv` | 16,590 | each frame ×2 | Same columns as `frames_label_full.csv` (**no mask path**). The 2 rows of a pair differ only in `frame_id`; `video_id` differs from the other files. The usg_area differs from `frames_label_full.csv` in 2,738 rows (older or newer area detection, unverified). **Do not use.** |
| `frames_label_full_final_all.csv` | 13,069 | polygon or point | Join of frames × polygons. **Training input.** 13,069 unique polygon_id, 8,295 frames, 247 videos |
| `polygons.csv` | 13,069 | polygon or point | Same polygons (same video, frame, label, points), but **different polygon_id** (0 overlap) and its own mask paths. Mask files on disk use the final_all ids |
| `frames.pkl` | 122,260 | every frame | 344 videos. Has `frame_usg_area_idx_*` for **every** frame, also for unlabeled videos (useful for cropping SSL data) |
| `polygon.pkl` | 13,069 | polygon | = final_all polygon part (same ids) |
| `video.pkl` | 344 | video | `name_cvat, name_video` (original file name in CVAT), `video_subfolder_path` (`<folder>/task_N`), `task_status` (completed 204 / annotation 140), `folder_class` (CVAT folder), `project_class` (config.json class), `video_resolution_x/y`, `length`, `fps`, `task_id` |

The pickles are **zip-compressed** pandas pickles: `pd.read_pickle(path, compression="zip")`. A plain `pickle.load`
fails with "persistent id". They were written by an older pandas and load fine with pandas 3.0.6.

### 2.2 Columns of `frames_label_full_final_all.csv`
| Column | Meaning |
|---|---|
| `frame_id` | random 8-char id of the frame |
| `video_id_x`, `video_id_y` | random video ids from two merged tables (merge artifact, they differ) |
| `name_cvat` | video name = folder name under `video_frames/` and `video_masks/`. **Use this as the video key** |
| `frame` | 0-based frame index → `frame_<frame>.png` |
| `frame_path` | `/video_frames/<video>/frame_N.png`, relative to the dataset root (leading `/`) |
| `frame_usg_area_idx_0..3` | `(y0, y1, x0, x1)`: vertical extent of the scan sector and the x-range of its top part (used by `crop_box` in `vjepa_seg/data.py`) |
| `frame_cropped_path` | `cropped/video_frames/<video>/frame_N.png` (no leading `/`) |
| `polygon_id` | 8-char id, part of the mask file name |
| `type` | `polygon` (12,964) or `points` (105) |
| `polygon_label` | class name (see §3) |
| `points` | JSON list of x,y pairs flattened `[x0, y0, x1, y1, ...]` in original frame pixels |
| `mask_path` | `/video_masks/<video>/frame_<N>_<label>_<polygon_id>.png` |
| `mask_cropped_path` | `cropped/video_masks/...` |
| `aline ... spleen` (12 bool flags) | labels present on the **frame** (any polygon), incl. `lungpoint`, `s1`, `s2` |

Sanity: all 13,069 mask paths and all frame paths exist on disk; there are no orphan masks; all mask names follow the
pattern; masks are 8-bit with values {0, 255}, have the same size as their frame, and none is empty. 12 polygons are exact
duplicates (same video, frame, label and points). Training unions them, so they are harmless. 4 frames have broken
`usg_area` (`Sonoscape_..._071251_26.avi` f470, `..._151030_31.avi` f160, `002_image_791648691780.mp4` f30/f130);
`crop_box` falls back to the full frame for these.

---

## 3. Videos, frames and classes

### 3.1 Videos per device
Device is inferred from the name. Resolution and fps come from `video.pkl` and match the PNG headers for 344/344 videos.

| Device | Videos | With CSV masks | Frames total | Annotated frames | Resolution | fps |
|---|---|---|---|---|---|---|
| Lumify (Philips, all `*image_<id>.mp4`) | 153 | 89 | 38,152 | 2,432 | 1280×720 (122), 3840×2160 (31) | 30 (62), 20 (61), 16–28 (30) |
| Sonoscape | 58 | 26 | 39,607 | 1,478 | 640×480 | 54 (38), 33 (20) |
| Hitachi | 83 | 83 | 25,049 | 2,682 | 800×600 (63), 1024×768 (20) | 30.3 |
| Old dataset | 47 | 46 | 17,043 | 1,368 | 640×480 (29), 854×480 (18) | 54 (29), 29.97 (18) |
| Unknown (3 videos, §1.2) | 3 | 3 | 2,409 | 326 | 640×480 | 54 / 33 |
| **Total** | **344** | **247** | **122,260** | **8,286** | | |

Frames per video: min 108, p25 239, median 300, p90 721, max 999 (≈10 s clips; Sonoscape clips are longer).
Annotated frames per labeled video: min 5, median 31, max 207.

**Probe type** is not stored explicitly. It can be inferred (unverified): CVAT folders "konvex" (convex) and "linear";
Hitachi preset `Adult-_Abd-U` (abdominal, convex: 18 videos, all in the convex folder) vs `MSK` (musculoskeletal,
linear: 63 videos; 2 videos `220727a/b.AVI` have no preset in the name). The convex videos are the ones with lung/liver/spleen; pleural-line classes come from linear-type
views.

### 3.2 Classes (training CSV, `type == polygon`)
Each training sample is one annotated frame. One pixel can belong to several classes, so the head is multi-label.
"Measurements" are groups from `measurement_key` in `vjepa_seg/make_split.py`; "subjects" are the subject-number
hint from §5 (unverified).

| Class | Polygons | Frames | % of frames | Videos | Measurements | Subjects (hint) | Devices (videos) | Mask area, % of crop (p10 / median / p90) |
|---|---|---|---|---|---|---|---|---|
| lungslidingpresent | 6,182 | 5,413 | 65.3 | 152 | 68 | 89 | Hitachi 53, Lumify 47, old 27, Sonoscape 23, ? 2 | 0.36 / 0.84 / 2.5 |
| lungslidingabsent | 1,715 | 1,585 | 19.1 | 45 | 29 | 42 | Hitachi 20, old 19, Sonoscape 3, ? 2, Lumify 1 | 0.35 / 1.14 / 3.4 |
| lung | 1,474 | 1,342 | 16.2 | 58 | 23 | 28 | Lumify 38, Hitachi 20 | 0.54 / 3.4 / 15.8 |
| aline | 1,550 | 1,151 | 13.9 | 41 | 21 | 25 | Lumify 19, Hitachi 16, Sonoscape 6 | 0.21 / 0.43 / 1.1 |
| spleen | 723 | 714 | 8.6 | 34 | 22 | 24 | Lumify 22, Hitachi 11, ? 1 | 1.1 / 3.3 / 8.9 |
| liver | 647 | 647 | 7.8 | 30 | 18 | 19 | Lumify 20, Hitachi 10 | 4.1 / 9.1 / 18.5 |
| bline | 450 | 389 | 4.7 | 35 | 21 | 26 | Hitachi 18, Lumify 14, Sonoscape 3 | 0.17 / 0.79 / 3.8 |
| pleural_effusion | 112 | 112 | 1.4 | **5** | **4** | 3 | Lumify 4, ? 1 | 1.4 / 4.3 / 19.2 |
| lung_atelectasis | 111 | 111 | 1.3 | **5** | **4** | 3 | Lumify 4, ? 1 | 4.3 / 7.6 / 22.1 |

The crop is `crop_box(usg_area, margin=1.3)`, the same as in training. Instances per frame: up to 3 for
aline/bline/lung/sliding (mean 1.08–1.35), always 1 for liver/effusion/atelectasis.
Labels per frame: 1 label 5,241 frames, 2 labels 2,912, 3 labels 133.

**Point annotations** (`type == points`; ignored by training): `lungpoint` 77 (only 2 videos:
`x211119--131441_20211119_MSK_0003LPAB.AVI`, `x_20180621_161347_1853 LPNO LUNG POINT.avi`), lungslidingpresent 19,
aline 3, bline 2, lungslidingabsent 2, s1 1, s2 1. Their masks are a few pixels. The 25 non-lungpoint points lie partly
outside the scan area and are probably mis-clicks (unverified).

**Crop coverage:** with the 1.3 crop, 94.9 % of the polygons are fully inside (pixel-exact: one pixel outside counts as cut) and 99.3 % lose at most 5 % of their area. Crops that lose more than 5 % of their area:
lung_atelectasis 26/111, lungslidingabsent 21, liver 19, lungslidingpresent 14, aline 5.

### 3.3 Co-occurrence (frames with both labels)
| | lung | spleen | liver | aline | bline | atel. | sl.absent | sl.present | effusion |
|---|---|---|---|---|---|---|---|---|---|
| lung | 1342 | 591 | 606 | 6 | 2 | 0 | 0 | 0 | 0 |
| spleen | | 714 | 0 | 3 | 2 | 71 | 0 | 0 | 72 |
| liver | | | 647 | 0 | 0 | 40 | 0 | 0 | 40 |
| aline | | | | 1151 | 17 | 0 | 59 | 919 | 0 |
| bline | | | | | 389 | 0 | 0 | 270 | 0 |
| atelectasis | | | | | | 111 | 0 | 0 | 111 |
| sl.absent | | | | | | | 1585 | 502 | 0 |
| sl.present | | | | | | | | 5413 | 0 |

There are two disjoint "worlds". **Pleural-line views** (sliding ± A/B-lines) and **convex views above the diaphragm**
(lung + liver or spleen; effusion + atelectasis + liver/spleen) share almost no frames. Atelectasis always comes
with effusion. Sliding present and absent on the same frame (502 frames, 13 videos) are the lung point videos.
Most common label sets: sl.present alone 3,739; sl.absent alone 1,024; aline + sl.present 902; liver + lung 606;
lung + spleen 586; sl.absent + sl.present 502; bline + sl.present 253.

### 3.4 Per CVAT category folder
A video can sit in several folders (17 videos are in 2–3 tasks, mostly "A-linie"/"B-linie" + "Lung sliding present"),
so folder rows overlap. "Hidden" = annotated only as CVAT tracks, missing from the CSV (§4.1).

| CVAT folder (meaning) | config class | Videos | CSV-labeled | Hidden (tracks) | Annotated frames (CSV) | Classes in CSV (frames) |
|---|---|---|---|---|---|---|
| `USG` (uncategorised: Sonoscape + Lumify_001) | none | 70 | 26 | 0 | 1,478 | sl.present 1231, aline 255, sl.absent 246, bline 27 |
| `USG - A - linie` (A-lines) | a_lines | 28 | 22 | 6 | 791 | aline 709, sl.present 649, bline 29 |
| `USG - A - linie nehodnotitelne pre hlbku` (A-lines not evaluable for depth) | a_lines_not_valid | 21 | **0** | 1 | 0 | — |
| `USG - B - linie` (B-lines) | B_lines | 30 | 23 | 7 | 841 | sl.present 738, bline 290, aline 96 |
| `USG - Bez znakov konvex vlavo` (no signs, convex, left) | no_signs_conv_left | 20 | 20 | 0 | 406 | spleen 378, lung 369 |
| `USG - bez znakov konvex vpravo` (no signs, convex, right) | no_signs_conv_right | 20 | 18 | 0 | 351 | lung 351, liver 342 |
| `USG - Bez znakov linear` (no signs, linear) | no_signs_lin | 19 | 19 | 0 | 602 | sl.present 568, aline 40, bline 4 |
| `USG - konvex sonda nad branicou - radiol. klinika bez urcenia strany` (convex above diaphragm, radiology, side unknown) | conv_radio | 20 | 20 | 0 | 636 | lung 622, liver 265, spleen 263 |
| `USG - Lung point` | lung_poing | 17 | 14 | 3 | 672 | sl.absent 642, sl.present 532 |
| `USG - Lung sliding present (aj ine znaky - radiol. klin.)` (also other signs, radiology) | lung_sliding_present | 39 | 39 | 0 | 1,301 | sl.present 1187, aline 412, bline 140 |
| `USG - Lung sliding absent (aj ine znaky - radiol. klin.)` | lung_sliding_absent | 9 | 9 | 0 | 279 | sl.absent 279 |
| `USG - Vypotky vlavo` (effusion, left) | effusion_left | 8 | 3 | **5** | 73 | spleen 73, effusion 72, atelectasis 71 |
| `USG - Vypotky vpravo` (effusion, right) | effusion_left (**bug**, should be right) | 10 | 2 | **8** | 40 | atelectasis 40, liver 40, effusion 40 |
| `USG_old_dataset` | old | 47 | 46 | 1 | 1,368 | sl.present 950, sl.absent 418 |

CVAT task status: 221 completed, 141 "annotation" (in progress). The status does not predict whether a task has
annotations.

### 3.5 Labeled / unlabeled
- **247 videos** have CSV polygons (all are in `splits/measurement_70_15_15.json`).
- **97 videos** have no CSV polygons (38,531 frames):
  - **31** have CVAT track annotations (§4.1): 30 Lumify + `Old_dataset_LSP_10.mp4`.
  - **66** have no annotation at all (31,036 frames): 32 Sonoscape (folder `USG`), 12 `Lumify_001_*`
    (6 of them duplicates of labeled `001_image_*`), 20 Lumify from "A-lines not evaluable for depth",
    2 from "no signs convex right".
- The video-level label of the 66 unannotated videos is limited to their CVAT folder (`USG` = none; the 20 "A-lines not
  evaluable" = A-lines present but depth not evaluable) and nothing else. `mmode/` does not cover them.

---

## 4. Labels that are not used yet

### 4.1 CVAT tracks dropped from the CSV (highest value)
`annotations.json` stores 1,777 tracks besides 13,069 shapes. Almost every track is a single keyframe followed by an
"outside" frame, so each one is just a per-frame polygon drawn in track mode. The CSV pipeline exported only the
`shapes`, so all tracks are lost.

| Label | Hidden frames | Hidden videos | CSV today (frames / videos) |
|---|---|---|---|
| lungslidingpresent | 546 | 18 | 5,413 / 152 |
| lung_atelectasis | **270** | **13** | 111 / 5 |
| pleural_effusion | **257** | **13** | 112 / 5 |
| liver | 192 | 10 | 647 / 30 |
| aline | 150 | 6 | 1,151 / 41 |
| lungslidingabsent | 140 | 3 | 1,585 / 45 |
| bline | 101 | 7 | 389 / 35 |
| spleen | 69 | 4 | 714 / 34 |

- 849 frames in 31 videos, plus 7 extra lungslidingpresent keyframes in the labeled video
  `x220427--090640_20220427_MSK_0005lp.AVI` (a multi-keyframe track).
- With them, effusion and atelectasis would have 18 videos in ~17 measurement groups instead of 5 videos in 4.
  The group count is an upper bound, because `x_image_*` and `image_*` videos form singleton groups and their patients
  are unknown.
- 62 tracks are `polyline`: 57 lungslidingpresent in `020_image_154606543088800.mp4` (a pleural line drawn as a line)
  and 5 in effusion videos. One track is `points`. These need rasterising with a line width or must be skipped.
- To use them: parse `annotations.json` (`tracks[].shapes[]` with `outside == false`), rasterise the polygons at the
  video resolution (`video.pkl`), and add them to the index and split. `scripts/analyze_data.py::raw_cvat_annotations`
  already collects them. Tracks in "interpolation" mode would need interpolation between keyframes; only 2 tracks have
  several keyframes.

### 4.2 `mmode/sliding_metafile.json`: video-level lung sliding labels
247 entries (exactly the 247 CSV-labeled videos): `{video_name, video_class, cut_interval}`.

| video_class | Videos | Meaning (unverified) | Folders | Devices |
|---|---|---|---|---|
| `ls_p` | 139 | lung sliding present | A-linie 22, B-linie 23, USG 23, sliding present 39, old 27, no-signs linear 19 | Lumify 46, Hitachi 43, old 27, Sonoscape 23 |
| `ls_a` | 32 | lung sliding absent | old LSA 19, sliding absent 9, USG 3, lung point 1 | old 19, Hitachi 10, Sonoscape 3 |
| `lp` | 13 | lung point | Lung point 13 | Hitachi 10, ? 2, Lumify 1 |
| `g` | 63 | no pleural sliding assessment (convex/abdominal views: no-signs convex left/right, convex radiology, effusion) | | Lumify 42, Hitachi 20, ? 1 |

`cut_interval` (170 entries, e.g. `[[15, 278]]`) is a frame range, probably the stable part of the clip used to build
M-mode images (unverified). **Use:** a video-level classification target for lung sliding / pneumothorax (absent sliding
and lung point are the main pneumothorax signs): 139 present vs 32 absent vs 13 lung point. It could also serve as an
auxiliary video loss for the segmentation model.

### 4.3 `ablines/`: A-line vs B-line video classification folds
- `full_filtered_videos_and_frames.json`: 158 entries / 151 unique videos. Each entry has `label`, `probe_type`
  (hitachi/lumify/sonoscape/old) and the CSV frames. **Label meaning** (derived from frame flags):
  `0` = no A/B-lines (sliding only, incl. lung point; 86 videos), `1` = A-lines (39), `2` = B-lines (33).
  7 Hitachi videos have both A and B and appear twice (label 1 and 2).
- `AAAAAAB/video/fold_k.json`: 10 folds over 153 videos (`{name, label, subset}`), only `train`/`test` (~16 test videos
  per fold), at **video level**. The test sets are not disjoint only because of the 7 double-listed videos.
  This is all pleural-line videos with polygons.
- `AAAAAAA/video/fold_k.json`: the same over a 47-video subset (46 Lumify + 1 unknown): Lumify A-linie (14, label 1),
  B-linie (12, label 2), no-signs linear (19) and lung point (2).
- The folds are **not leakage-safe**: 2–5 (AAAAAAA) or 8–12 (AAAAAAB) measurement groups appear in both train and test of
  the same fold. They are unrelated to `splits/measurement_70_15_15.json`.
- **Use:** video- or frame-level A/B-line classification labels. They come from the same polygons, so they add no new
  information beyond the per-video A/B label, but they give ready-made comparison folds from the previous work.

### 4.4 `pleura_segmentation/all_probes_01/`
10 folds (`{name, label: "", probe, subset}`, train/test, 15–16 test videos), 152 videos = **exactly the videos with
`lungslidingpresent` polygons** (sonoscape 23, lumify 47, hitachi 55, old 27). The 32 videos that have only absent
sliding are not included. The earlier project apparently trained "pleura" segmentation on the sliding polygons
(unverified). There are **no separate pleura masks**. The CVAT label set contains `pleura`, `rib`, `rib_shadow`,
`diaphragma`, but they have 0 annotations.

### 4.5 Other weak labels
- **CVAT label set** (in every `task.json`): also `d_normal`, `d_pneumonia`, `d_pneumotorax`, `d_pulmorary_eodema`
  (diagnoses), `s1..s6`, `s_extra` (scan zones?), `pleura`, `rib`, `rib_shadow`, `diaphragma`. **None is used**
  (0 tags, 0 shapes except one s1/s2 point). There are no diagnosis labels in this revision.
- **Left/right side:** only from the folder (convex left = spleen side, convex right = liver side; effusion left/right).
  Consistent with the data: left folders have spleen, right folders have liver.
- **Hitachi file-name suffixes** (clinician hints, unverified): `s` sliding (13), `lsa` sliding absent (9), `lp`/`lpq`
  lung point (7), `bs`/`Bs`/`b` B-lines (+sliding) (9), `as`/`As` A-lines + sliding (5), `LPAB`/`LPB` lung point with A/B
  (4), `AB,s` (1); 33 without suffix. Old dataset names encode `LSA`/`LSP`.
- **"A-lines not evaluable for depth":** 21 Lumify videos, 20 without any annotation. The folder itself is a weak
  video label.

### 4.6 `generated_data/` (synthetic)
`a_pix2pix_1` and `a_wsgan_1`: 1,000 image/mask pairs each, 512×256 (h×w), all flagged `lungslidingpresent`, label 1.
They have CSV + JSON in the `ablines` format with `probe_type` = generator name. `a_1_2_2024`: 300 `FakeMask-*.png`.
These are GAN outputs from earlier work. They are not real data; use them only as an explicitly marked augmentation
experiment.

---

## 5. Identity: patients, measurements, leakage

- **There is no patient ID field** in any table.
- **Measurement/session** (as in `make_split.py`): Hitachi `x<YYMMDD>--<HHMMSS>` = one examination session (19 groups);
  Sonoscape `<NNN>_<YYYYMMDD>` (6 groups); Lumify `<NNN>_image_*` → `nnn:<NNN>` (20 groups); everything else is its own
  group (52 singleton groups: old dataset, `x_image_*`, `Lumify_*`, unknown). Total 97 groups for the 247 videos.
- **Subject number hints** (unverified, but consistent): `pacient <K>` / `<K><letter> x...` for Hitachi, and `<NNN>` for
  Sonoscape/Lumify. Example: `Lumify_001_2021-09-28_14_55` and `Sonoscape_..._001_20210928_1446..1454` were recorded
  minutes apart, so they are very likely the same patient on two devices.
- **Leakage in the current split** (`splits/measurement_70_15_15.json`; train 170 videos / 5,778 frames / 63 groups,
  val 35 / 1,250 / 15, test 42 / 1,258 / 19). These likely subjects span subsets:

  | Subject hint | Subsets | Why |
  |---|---|---|
  | pacient 10 | train (`x220723--140506`) / test (`x220727--101956`) | same patient, two sessions 4 days apart |
  | 001 | train (Sonoscape 001) / val (`001_image_*` Lumify) | same day, different device |
  | 002 | train (Sonoscape 002 0929, 1008; `002_image_*`) / val (Sonoscape 002 0930) | follow-up days split |
  | 003 | train (Sonoscape 003) / test (`003_image_*`) | |
  | 008 | train (`008_20211006_...avi`) / val (`008_image_*`) | |

  A patient-level split should group by the subject hint (`subject_hint()` in the script) and treat singleton names as
  unknown. Confirm the IDs with the data owner.
- **Exact duplicates:** 6 videos are byte-identical (frame 0 and the middle frame, md5) under
  `001_image_<id>.mp4` and `Lumify_001_2021-09-28_14_55_image_<id>.mp4`. The `001_image_*` copies are labeled
  (5 in val, 1 unlabeled). The `Lumify_001_*` copies are unlabeled, so SSL on "all unlabeled videos" would see val frames.
  Exclude `Lumify_001_*_image_{1039906428641,1123847146081,211589708848,316711470542,361800351587,902463875931}.mp4`.
- Per-class split balance (frames / videos / groups):
  effusion and atelectasis are 72/3/2 train, 20/1/1 val, 20/1/1 test. Each val/test score for these classes therefore
  rests on one video.

---

## 6. Suitability for training

- **Temporal sparsity:** annotations on ~every 10th frame (89 % of annotated frames have `frame % 10 == 0`). The frames in
  between are unlabeled but available, which suits clip models (V-JEPA) and temporal consistency or pseudo-labels.
- **Class imbalance (frames):** sl.present 5,413 vs effusion 112 / atelectasis 111 (≈ 48:1). In pixels, A-lines
  (median 0.43 % of crop) and B-lines (0.79 %) are tiny thin structures, while liver/atelectasis cover 8–9 %.
- **Tiny classes:** effusion/atelectasis have 5 videos and ~3 subjects. Recovering the CVAT tracks (§4.1) is the cheapest
  fix (+13 videos each).
- **Label-noise hints:** 12 duplicate polygons; 4 broken usg areas; 25 stray point annotations; sliding present + absent on
  the same frame (lung point, intended); 7 videos labeled both A and B in `ablines`; the inconsistent folder → class
  mapping in `config.json`; "A-lines" folders also contain B-line polygons (29 frames) and vice versa. Polygon quality
  itself was not assessed (frames not viewed).
- **Unlabeled video for SSL / domain adaptation:** 122,260 frames in total. 38,531 frames in the 97 videos without CSV
  masks, of which 31,036 are in the 66 truly unannotated ones (minus the 6 duplicates, 1,495 frames). Also 75,434
  unannotated frames lie inside the labeled videos. `frames.pkl` gives a usg_area for every frame.
- **Consistency:** CSV ↔ disk is fully consistent (0 missing frames/masks, 0 orphan masks, frame indices contiguous,
  `video.pkl.length` = number of PNGs for 344/344 videos, PNG size = video.pkl resolution for 344/344).
  `cropped/` is a per-frame tight crop whose size differs from the usg_area box (0/344 exact matches; the crop rule
  is unknown). Our pipeline does not use it.

---

## 7. How to use

**The training pipeline reads** (`vjepa_seg/data.py`, `vjepa_seg/make_split.py`):
1. `frames_label_full_final_all.csv`, rows with `type == "polygon"` and `polygon_label` in the 9 classes of
   `vjepa_seg/classes.py`; key = (`name_cvat`, `frame`); columns `frame_path`, `mask_path`, `frame_usg_area_idx_0..3`.
2. `video_frames/<name_cvat>/frame_<N>.png` (clip frames around the annotated one; the frame count comes from listing the dir).
3. `video_masks/<name_cvat>/frame_<N>_<label>_<polygon_id>.png` (binary, >127 = foreground, full frame size).
4. `splits/measurement_70_15_15.json` (`[{name, subset, group}]`, 247 videos).

Nothing else under `revision_8/` is read today: not `cropped/`, the pickles, `cvat_project_raw_unzip/`, `ablines/`,
`mmode/` or `generated_data/`. To sync only what training needs, send the CSV, `video_frames/` and `video_masks/`
(~15 GB), not the 32 GB tree.

**Gotchas**
- Paths in the CSV start with `/` (`/video_frames/...`), so strip it before `os.path.join(root, ...)`. The cropped paths
  have no leading slash.
- Video names contain spaces and commas (`... MSK_0002 AB,s.AVI`). Quote them in shell. The `csv` module handles the
  quoted `points` column.
- The 2 zipped video dirs (`x220724--071042_20220724_Adult-_Abd-U_0007.AVI`, `x220819--070303_20220819_MSK_0006s.AVI`)
  must be unpacked on any new copy (inside a SLURM job on servers). Otherwise their rows are silently skipped.
- Frame names are not zero-padded, so sort them numerically.
- Use `name_cvat` as the video key. `video_id*` columns differ between files, and `polygons.csv` has different polygon_ids.
- `frames_label_full_with_mask_path.csv` has no mask paths and duplicated rows. Ignore it.
- Pickles: `pd.read_pickle(p, compression="zip")`.
- `config.json`: "Vypotky vpravo" → `effusion_left` is wrong (should be right); `lung_poing` is a typo.
- Don't treat the 97 "unlabeled" videos as unlabeled: 31 have track annotations (§4.1), and 6 are duplicates of labeled
  videos (§5).
- Classes are multi-label: sliding strips overlap A-lines; effusion overlaps atelectasis.
