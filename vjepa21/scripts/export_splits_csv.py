"""Write the data splits as plain CSV tables (readable without the code).

splits/lus_cv5_folds.csv : one row per lung ultrasound video (data v2, 278 videos):
    video, subject_group, test_fold, annotated_frames, frames per class, lung_point_frames,
    run0 ... run4 = role of the video (train / val / test) in CV run k (= checkpoints fold<k>)
splits/brats_patient_split.csv : one row per BraTS scan: scan, patient, subset, glioma, site

Run on the Mac from the code root (pandas needed for the LUS counts):
    python -I scripts/export_splits_csv.py --csv <revision_8>/frames_label_v2.csv --splits splits
"""

import argparse
import csv
import json
import os
from collections import defaultdict

CLASSES = ["lung", "spleen", "liver", "aline", "bline", "lung_atelectasis",
           "lungslidingabsent", "lungslidingpresent", "pleural_effusion"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="frames_label_v2.csv")
    p.add_argument("--splits", default="splits")
    args = p.parse_args()

    labels = defaultdict(set)  # (video, frame) -> classes
    with open(args.csv, newline="") as f:
        for r in csv.DictReader(f):
            if r["type"] == "polygon" and r["polygon_label"] in CLASSES:
                labels[(r["name_cvat"], int(r["frame"]))].add(r["polygon_label"])
    per_video = defaultdict(lambda: defaultdict(int))
    for (video, _), cls in labels.items():
        v = per_video[video]
        v["annotated_frames"] += 1
        for c in cls:
            v[c] += 1
        if {"lungslidingpresent", "lungslidingabsent"} <= cls:
            v["lung_point_frames"] += 1

    runs = [json.load(open(os.path.join(args.splits, f"patient_v2_cv5_fold{k}.json"))) for k in range(5)]
    rows = {}
    for k, run in enumerate(runs):
        for e in run:
            row = rows.setdefault(e["name"], dict(video=e["name"], subject_group=e["group"], test_fold=None))
            row[f"run{k}"] = e["subset"]
            if e["subset"] == "test":
                row["test_fold"] = k
    cols = ["video", "subject_group", "test_fold", "annotated_frames", *CLASSES, "lung_point_frames",
            *[f"run{k}" for k in range(5)]]
    out = os.path.join(args.splits, "lus_cv5_folds.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for name in sorted(rows, key=lambda n: (rows[n]["test_fold"], rows[n]["subject_group"], n)):
            r = rows[name]
            r.update({c: per_video[name][c] for c in ["annotated_frames", *CLASSES, "lung_point_frames"]})
            w.writerow(r)
    print(f"{out}: {len(rows)} videos")

    brats = json.load(open(os.path.join(args.splits, "brats_patient_70_15_15.json")))
    out = os.path.join(args.splits, "brats_patient_split.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scan", "patient", "subset", "glioma", "site"])
        for e in brats:
            w.writerow([e["name"], e["patient"], e["subset"], e.get("glioma", ""), e.get("site", "")])
    print(f"{out}: {len(brats)} scans")


if __name__ == "__main__":
    main()
