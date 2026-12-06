"""Confusion figures for all 9 classes (LUS-023 / LUS-024), A (segmentation + area threshold) vs B (classifier).

Multi-label task (one frame can contain several classes), so there are two views:
  per_class_2x2_<A|B>.png   one 2x2 matrix per class (GT present/absent x predicted present/absent)
  class_confusion.png       rows = GT class i, cols = predicted class j. Diagonal: share of the frames with class i
                            on which i is predicted (sensitivity). Off-diagonal: share of the frames with class i but
                            WITHOUT class j in the GT on which j is predicted (= wrong extra class j on frames of i)
Inputs: *_test_pooled.npz + presence_report.json of scripts/presence_analysis.py.
Run locally:  python scripts/presence_confusion_all.py --a <dir A> --b <dir B> --out <dir>
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from presence_figures import INK, INK2, SURFACE, NAMES

CLASSES = ["lung", "spleen", "liver", "aline", "bline", "lung_atelectasis", "lungslidingabsent",
           "lungslidingpresent", "pleural_effusion"]
SHORT = ["lung", "spleen", "liver", "A-line", "B-line", "atelectasis", "sliding\nabsent", "sliding\npresent",
         "effusion"]
CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f3f7fd", "#2a78d6", "#0d366b"])
UNIT = {"A": "% of crop", "B": "probability"}


def load(d, k):
    z = np.load(os.path.join(d, f"{k}_test_pooled.npz"))
    key = "A_segmentation" if k == "A" else "B_classifier"
    rep = json.load(open(os.path.join(d, "presence_report.json")))[key]
    return z["pred"].astype(bool), z["y"] == 1, rep


def cell(ax, share, text, i, j):
    ax.text(j, i, text, ha="center", va="center", fontsize=8, color="white" if share > 0.45 else INK)


def per_class(P, Y, rep, k, path):
    fig, axes = plt.subplots(3, 3, figsize=(9.5, 9.6))
    for ax, (i, c) in zip(axes.flat, enumerate(CLASSES)):
        y, p = Y[:, i], P[:, i]
        cm = np.array([[(p & y).sum(), (~p & y).sum()], [(p & ~y).sum(), (~p & ~y).sum()]])
        share = cm / cm.sum(1, keepdims=True)
        ax.imshow(share, cmap=CMAP, vmin=0, vmax=1)
        names = [["TP", "FN"], ["FP", "TN"]]
        for a in range(2):
            for b in range(2):
                cell(ax, share[a, b], f"{names[a][b]} {cm[a, b]}\n{share[a, b]:.0%}", a, b)
        t = rep["per_class"][c]["threshold_per_fold"]
        acc = (cm[0, 0] + cm[1, 1]) / cm.sum()
        ax.set_title(f"{c}\nacc {acc:.3f} · thr {np.median(t):.3g} {UNIT[k]}", fontsize=9, color=INK, loc="left")
        ax.set_xticks([0, 1], ["pred +", "pred −"], fontsize=8)
        ax.set_yticks([0, 1], ["GT +", "GT −"], fontsize=8)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f"{NAMES[k]}\nconfusion per class, test {len(Y)} frames (5 folds pooled); thr = median over folds; "
                 f"row % = share of GT row", color=INK, fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def class_confusion(data, path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6))
    for ax, (k, (P, Y, _)) in zip(axes, data.items()):
        n = Y.sum(0)
        m = np.array([[(P[:, j] & Y[:, i]).sum() / max(n[i], 1) if i == j else
                       (P[:, j] & Y[:, i] & ~Y[:, j]).sum() / max((Y[:, i] & ~Y[:, j]).sum(), 1)
                       for j in range(len(CLASSES))] for i in range(len(CLASSES))])
        ax.imshow(m, cmap=CMAP, vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                cell(ax, m[i, j], f"{m[i, j]:.2f}", i, j)
        ax.set_xticks(range(len(CLASSES)), SHORT, fontsize=8)
        ax.set_yticks(range(len(CLASSES)), [f"{s.replace(chr(10), ' ')} ({n[i]})" for i, s in enumerate(SHORT)],
                      fontsize=8)
        ax.set_xlabel("predicted class", color=INK2)
        ax.set_ylabel("ground truth class (frames)", color=INK2)
        ax.set_title(f"{NAMES[k]}\nexact match of all 9 labels: {(P == Y).all(1).mean():.3f}", color=INK,
                     fontsize=10.5, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Row = GT class i. Diagonal: i predicted (sensitivity). Off-diagonal: class j predicted although j is "
                 "not in the GT of that frame (wrong extra class)", color=INK, fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    data = {"A": load(args.a, "A"), "B": load(args.b, "B")}
    for k, (P, Y, rep) in data.items():
        per_class(P, Y, rep, k, os.path.join(args.out, f"per_class_2x2_{k}.png"))
    class_confusion(data, os.path.join(args.out, "class_confusion.png"))
    print("saved", sorted(os.listdir(args.out)))


if __name__ == "__main__":
    main()
