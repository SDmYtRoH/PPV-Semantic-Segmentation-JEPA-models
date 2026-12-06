"""Convert the BraTS archive (FLAIR = t2f + seg per case, NIfTI) to fast-loading arrays. Runs inside a SLURM job.

Input: filtered_dataset.zip (filtered_dataset/<case>/<case>-{t2f,seg}.nii.gz, 182x218x182 MNI volumes, 1 mm).
Output in --out:
    img/<case>.npy   uint8 (Z, H, W) = (182, 182, 218) axial slices; FLAIR scaled per case from the 0.5-99.5 percentile
                     of brain voxels (> 0) to 1-255, background 0
    seg/<case>.npy   uint8 (Z, H, W) labels 0-4 (1 NETC, 2 SNFH/edema, 3 ET, 4 resection cavity)
    cases.json       per case: slices with brain, slices with tumour (labels 1-3), voxel counts per label
"""

import argparse
import json
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np


def convert(args):
    case, src, out = args
    img = np.asarray(nib.load(os.path.join(src, case, f"{case}-t2f.nii.gz")).dataobj, dtype=np.float32)
    seg = np.asarray(nib.load(os.path.join(src, case, f"{case}-seg.nii.gz")).dataobj).round().astype(np.uint8)
    brain = img > 0
    lo, hi = np.percentile(img[brain], [0.5, 99.5]) if brain.any() else (0.0, 1.0)
    scaled = np.zeros(img.shape, np.uint8)
    scaled[brain] = (1 + np.clip((img[brain] - lo) / max(hi - lo, 1e-6), 0, 1) * 254).round().astype(np.uint8)
    # (X, Y, Z) -> (Z, X, Y): one axial slice per index
    np.save(os.path.join(out, "img", f"{case}.npy"), np.ascontiguousarray(scaled.transpose(2, 0, 1)))
    np.save(os.path.join(out, "seg", f"{case}.npy"), np.ascontiguousarray(seg.transpose(2, 0, 1)))
    z_brain = np.where(brain.any((0, 1)))[0]
    z_tum = np.where(((seg >= 1) & (seg <= 3)).any((0, 1)))[0]
    return case, dict(
        shape=list(scaled.transpose(2, 0, 1).shape),
        brain_z=[int(z_brain.min()), int(z_brain.max())] if len(z_brain) else None,
        tumour_z=[int(z_tum.min()), int(z_tum.max())] if len(z_tum) else None,
        voxels={str(l): int((seg == l).sum()) for l in range(5)},
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zip", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    raw = os.path.join(args.out, "raw")
    os.makedirs(os.path.join(args.out, "img"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "seg"), exist_ok=True)
    if not os.path.isdir(os.path.join(raw, "filtered_dataset")):
        with zipfile.ZipFile(args.zip) as z:
            z.extractall(raw)
    src = os.path.join(raw, "filtered_dataset")
    cases = sorted(c for c in os.listdir(src) if c.startswith("BraTS"))
    print(f"{len(cases)} cases", flush=True)
    info = {}
    with ProcessPoolExecutor(args.workers) as ex:
        for i, (case, rec) in enumerate(ex.map(convert, [(c, src, args.out) for c in cases], chunksize=4)):
            info[case] = rec
            if i % 100 == 0:
                print(i, case, rec, flush=True)
    with open(os.path.join(args.out, "cases.json"), "w") as f:
        json.dump(info, f, indent=1)
    shapes = {tuple(r["shape"]) for r in info.values()}
    labels = {l: sum(r["voxels"][l] > 0 for r in info.values()) for l in "1234"}
    print(f"shapes {shapes}; cases with label 1/2/3/4: {labels}; no tumour: "
          f"{sum(r['tumour_z'] is None for r in info.values())}", flush=True)


if __name__ == "__main__":
    main()
