"""Recover the polygons stored as CVAT *tracks*, which the original CSV export dropped (see data/DATA.md §4.1).

Reads cvat_project_raw_unzip/*/task_*/annotations.json and, for every track keyframe with outside == false and
type == polygon, rasterises a binary mask exactly like the existing video_masks/ (PIL polygon fill, 0/255, full
frame size; checked: IoU 0.9999 against the original masks, and CVAT frame numbers equal frame_<N>.png indices).

Writes (nothing existing is modified):
    <root>/video_masks_tracks/<video>/frame_<N>_<label>_<polygon_id>.png
    <root>/frames_label_v2.csv  = all rows of frames_label_full_final_all.csv + the recovered polygons
                                  (same columns; usg_area from frames.pkl; per-frame flag columns left empty)

Skipped: polyline/points tracks (no area), and polygons identical to an existing CSV polygon.
Multi-keyframe tracks contribute only their keyframes (no interpolation; 2 tracks in the whole dataset).
Runs on the Mac (needs pandas, numpy, PIL):
    python -I scripts/recover_cvat_tracks.py --root data/APVV_Lung/revision_8
"""

import argparse
import collections
import csv
import glob
import hashlib
import json
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

CLASSES = ["lung", "spleen", "liver", "aline", "bline", "lung_atelectasis",
           "lungslidingabsent", "lungslidingpresent", "pleural_effusion"]


def poly_key(video, frame, label, points):
    return (video, int(frame), label, tuple(round(p, 2) for p in points))


def polygon_id(key):
    return "T" + hashlib.sha1(repr(key).encode()).hexdigest()[:7].upper()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    args = p.parse_args()
    root = args.root

    with open(os.path.join(root, "frames_label_full_final_all.csv"), newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    existing = {poly_key(r["name_cvat"], r["frame"], r["polygon_label"], json.loads(r["points"]))
                for r in rows if r["type"] == "polygon"}

    frames = pd.read_pickle(os.path.join(root, "frames.pkl"), compression="zip")
    frames = frames.set_index(["name_cvat", "frame"])
    size_of = {}

    new_rows, seen = [], set()
    skipped = collections.Counter()
    added = collections.Counter()
    for ann in sorted(glob.glob(os.path.join(root, "cvat_project_raw_unzip", "*", "task_*", "annotations.json"))):
        with open(ann.replace("annotations.json", "task.json"), encoding="utf-8") as f:
            video = json.load(f)["name"]
        with open(ann, encoding="utf-8") as f:
            jobs = json.load(f)
        for job in jobs:
            for tr in job["tracks"]:
                label = tr["label"]
                for s in tr["shapes"]:
                    if s["outside"]:
                        continue
                    if s["type"] != "polygon":
                        skipped[f"{s['type']} {label}"] += 1
                        continue
                    if label not in CLASSES:
                        skipped[f"label {label}"] += 1
                        continue
                    key = poly_key(video, s["frame"], label, s["points"])
                    if key in existing or key in seen:
                        skipped["duplicate of an existing polygon"] += 1
                        continue
                    seen.add(key)
                    frame_rel = f"/video_frames/{video}/frame_{s['frame']}.png"
                    if not os.path.isfile(os.path.join(root, frame_rel.lstrip("/"))):
                        skipped["frame file missing"] += 1
                        continue
                    if video not in size_of:
                        with Image.open(os.path.join(root, frame_rel.lstrip("/"))) as im:
                            size_of[video] = im.size
                    pid = polygon_id(key)
                    mask_rel = f"/video_masks_tracks/{video}/frame_{s['frame']}_{label}_{pid}.png"
                    mask = Image.new("L", size_of[video], 0)
                    pts = s["points"]
                    ImageDraw.Draw(mask).polygon([(pts[i], pts[i + 1]) for i in range(0, len(pts), 2)], fill=255)
                    if not np.asarray(mask).any():
                        skipped["empty mask"] += 1
                        continue
                    os.makedirs(os.path.dirname(os.path.join(root, mask_rel.lstrip("/"))), exist_ok=True)
                    mask.save(os.path.join(root, mask_rel.lstrip("/")))
                    fr = frames.loc[(video, s["frame"])]
                    r = {k: "" for k in fields}
                    r.update(frame_id=fr["frame_id"], name_cvat=video, frame=s["frame"], frame_path=frame_rel,
                             frame_cropped_path=fr["frame_cropped_path"], polygon_id=pid, type="polygon",
                             polygon_label=label, points=json.dumps(pts), mask_path=mask_rel)
                    for i in range(4):
                        r[f"frame_usg_area_idx_{i}"] = fr[f"frame_usg_area_idx_{i}"]
                    new_rows.append(r)
                    added[label] += 1

    out = os.path.join(root, "frames_label_v2.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
        w.writerows(new_rows)

    print(f"original rows {len(rows)}, recovered polygons {len(new_rows)} -> {out}")
    print("recovered per class:", dict(added.most_common()))
    print("recovered videos:", len({r['name_cvat'] for r in new_rows}),
          "frames:", len({(r['name_cvat'], r['frame']) for r in new_rows}))
    print("skipped:", dict(skipped.most_common()))


if __name__ == "__main__":
    main()
