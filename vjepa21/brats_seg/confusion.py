"""Contingency tables of a BraTS run on the test set, from the saved predictions (test_preds/, no GPU).

1. Voxel confusion matrix of labels (rows GT, cols predicted) over brain voxels (FLAIR > 0):
   0 background, 1 NETC, 2 SNFH, 3 ET, 4 RC. Predicted regions are turned into one label per voxel:
   ET -> 3, else TC -> 1 (NETC), else WT -> 2 (SNFH), else RC -> 4, else 0.
2. Detection per region (2x2: present / absent), on two levels:
   scan  - the region is in the scan (GT) vs. the model predicts at least --min_vox voxels of it;
   slice - the same per axial brain slice (like frame-level presence in the ultrasound task).
Run from the code root:
    python -m brats_seg.confusion --root ... --split_json ... --run_dir outputs/brats_auglora_140437
Writes <run_dir>/confusion_test.json.
"""

import argparse
import json
import os

import numpy as np

from .data import REGIONS, load_split, regions

LABELS = ["background", "NETC", "SNFH", "ET", "RC"]


def pred_labels(pb):
    """packed region bits (..., H, W) -> one label per voxel (priority ET > TC > WT > RC)."""
    wt, tc, et, rc = [(pb >> k) & 1 for k in range(4)]
    out = np.zeros(pb.shape, np.uint8)
    out[rc > 0] = 4
    out[wt > 0] = 2
    out[tc > 0] = 1
    out[et > 0] = 3
    return out


def stats(cm):
    tp, fn, fp, tn = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    return dict(sensitivity=round(tp / max(tp + fn, 1), 4), specificity=round(tn / max(tn + fp, 1), 4),
                precision=round(tp / max(tp + fp, 1), 4), accuracy=round((tp + tn) / max(tp + tn + fp + fn, 1), 4))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--split_json", required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--min_vox", type=int, default=1, help="scan/slice counts as predicted positive from this many voxels")
    args = p.parse_args()
    cases = [c for c in load_split(args.split_json, "test")
             if os.path.isfile(os.path.join(args.run_dir, "test_preds", f"{c}.npz"))]
    vox = np.zeros((5, 5), np.int64)
    det = {lvl: {r: np.zeros((2, 2), np.int64) for r in REGIONS} for lvl in ("scan", "slice")}  # [gt yes/no][pred yes/no]
    for c in cases:
        img = np.load(os.path.join(args.root, "img", f"{c}.npy"))
        seg = np.load(os.path.join(args.root, "seg", f"{c}.npy"))
        pb = np.load(os.path.join(args.run_dir, "test_preds", f"{c}.npz"))["pred_bits"]
        brain = img > 0
        np.add.at(vox, (seg[brain], pred_labels(pb)[brain]), 1)
        gt_r = regions(seg)  # (Z, R, H, W)
        zs = np.where(brain.any((1, 2)))[0]
        for k, r in enumerate(REGIONS):
            g = gt_r[:, k].reshape(len(seg), -1).sum(1)
            q = ((pb >> k) & 1).reshape(len(seg), -1).sum(1)
            det["scan"][r][int(g.sum() == 0), int(q.sum() < args.min_vox)] += 1
            for z in zs:
                det["slice"][r][int(g[z] == 0), int(q[z] < args.min_vox)] += 1
    res = dict(n_cases=len(cases), min_vox=args.min_vox, labels=LABELS, voxel_matrix=vox.tolist(),
               voxel_recall={l: round(float(vox[i, i] / max(vox[i].sum(), 1)), 4) for i, l in enumerate(LABELS)},
               voxel_precision={l: round(float(vox[i, i] / max(vox[:, i].sum(), 1)), 4) for i, l in enumerate(LABELS)},
               detection={lvl: {r: dict(matrix=m.tolist(), **stats(m.tolist())) for r, m in d.items()}
                          for lvl, d in det.items()})
    with open(os.path.join(args.run_dir, "confusion_test.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
