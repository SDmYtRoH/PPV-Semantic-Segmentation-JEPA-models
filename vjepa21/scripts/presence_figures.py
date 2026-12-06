"""Figures for lung sliding presence (LUS-023 / LUS-024): confusion matrices and ROC curves, A (from segmentation)
vs B (classifier). Inputs: presence_report.json + *_test_pooled.npz written by scripts/presence_analysis.py.
Run locally:  python scripts/presence_figures.py --a <dir A> --b <dir B> --out <dir>
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = {"A": "#2a78d6", "B": "#eb6834"}  # categorical slots 1, 2
NAMES = {"A": "A: from segmentation (mask area)", "B": "B: classifier (attentive probe)"}
CATS = ["present", "absent", "lung point\n(both)", "none"]
SL = {"lungslidingpresent": 7, "lungslidingabsent": 6}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})


def roc(score, y):
    order = np.argsort(-score, kind="mergesort")
    y = y[order]
    tpr = np.concatenate([[0], np.cumsum(y) / y.sum()])
    fpr = np.concatenate([[0], np.cumsum(1 - y) / (1 - y).sum()])
    return fpr, tpr


def confusion(ax, cm, title):
    cm = np.array(cm)
    share = cm / cm.sum(1, keepdims=True)
    ax.imshow(share, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f3f7fd", "#2a78d6", "#0d366b"]),
              vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            dark = share[i, j] > 0.45
            ax.text(j, i, f"{cm[i, j]}\n{share[i, j]:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if dark else INK)
    ax.set_xticks(range(4), CATS, fontsize=8.5)
    ax.set_yticks(range(4), CATS, fontsize=8.5)
    ax.set_xlabel("predicted")
    ax.set_ylabel("ground truth (annotation)")
    ax.set_title(title, color=INK, fontsize=10.5, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rep = {"A": json.load(open(os.path.join(args.a, "presence_report.json")))["A_segmentation"],
           "B": json.load(open(os.path.join(args.b, "presence_report.json")))["B_classifier"]}
    npz = {"A": np.load(os.path.join(args.a, "A_test_pooled.npz")), "B": np.load(os.path.join(args.b, "B_test_pooled.npz"))}

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
    for ax, k in zip(axes, "AB"):
        c = rep[k]["sliding_confusion"]
        confusion(ax, c["matrix"], f"{NAMES[k]}\naccuracy {c['accuracy']:.3f}, {rep[k]['n_test_frames']} test frames")
    fig.suptitle("Lung sliding per frame: confusion matrix (5-fold CV, test folds pooled; row % = share of GT row)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "sliding_confusion.png"), dpi=200)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, (cls, k_idx) in zip(axes, SL.items()):
        ax.plot([0, 1], [0, 1], color=GRID, lw=1, ls="--")
        for k in "AB":
            fpr, tpr = roc(npz[k]["score"][:, k_idx], npz[k]["y"][:, k_idx])
            v = rep[k]["per_class"][cls]
            ax.plot(fpr, tpr, color=SERIES[k], lw=2, label=f"{NAMES[k]}, AUC {v['auc']:.3f}")
            ax.plot(1 - v["specificity"], v["sensitivity"], "o", ms=8, color=SERIES[k], mec=SURFACE, mew=2)
        ax.set_xlabel("1 - specificity (false positive rate)")
        ax.set_ylabel("sensitivity (true positive rate)")
        ax.set_title(cls.replace("lungsliding", "lung sliding "), color=INK, loc="left")
        ax.grid(color=GRID, lw=0.6)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        ax.legend(loc="lower right", fontsize=8, frameon=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("ROC on test frames; dot = threshold chosen on validation (Youden J)", color=INK, fontsize=11,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "sliding_roc.png"), dpi=200)
    print("saved", os.listdir(args.out))


if __name__ == "__main__":
    main()
