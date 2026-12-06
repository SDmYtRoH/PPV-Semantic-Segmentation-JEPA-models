"""Presence classification from (A) the segmentation model and (B) the attentive-probe classifier.

A: score of a class on a frame = predicted area (pixels with prob > 0.5, % of the 384x384 crop); input =
   vjepa_seg/presence_eval.py json (all CV folds, val + test).
B: score = classifier probability; input = preds.json of every fold (vjepa_seg/train_cls.py).
For every fold the threshold of each class is chosen on that fold's VAL frames (Youden J = sensitivity +
specificity - 1, ROC), then applied to its TEST frames; test frames of the 5 folds are pooled (out-of-fold).
Sliding: 4 categories from the two binary decisions: present only, absent only, both (= lung point), none.
Run locally (numpy only):  python scripts/presence_analysis.py --seg <presence.json> --cls "<glob of preds.json>" --out <dir>
"""

import argparse
import glob
import json
import os

import numpy as np

CLASSES = ["lung", "spleen", "liver", "aline", "bline", "lung_atelectasis", "lungslidingabsent",
           "lungslidingpresent", "pleural_effusion"]
SL_P, SL_A = CLASSES.index("lungslidingpresent"), CLASSES.index("lungslidingabsent")
FIXED = dict(area=[0, 0.05, 0.1, 0.25, 0.5, 1.0], max_prob=[0.1, 0.3, 0.5, 0.7, 0.9])
CATS = ["present", "absent", "lung point (both)", "none"]


def roc_auc(score, y):
    pos, neg = y.sum(), (1 - y).sum()
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def youden_threshold(score, y):
    """Threshold t (predict present if score > t) that maximises sensitivity + specificity - 1 on these frames."""
    if y.sum() == 0 or y.sum() == len(y):
        return float(np.max(score)), None
    cand = np.unique(score)
    cand = np.concatenate([[cand[0] - 1e-9], (cand[:-1] + cand[1:]) / 2, [cand[-1]]])
    best, bt = -2.0, cand[0]
    for t in cand:
        p = score > t
        sens = (p & (y == 1)).sum() / y.sum()
        spec = (~p & (y == 0)).sum() / (y == 0).sum()
        if sens + spec - 1 > best:
            best, bt = sens + spec - 1, t
    return float(bt), float(best)


def binary_stats(pred, y):
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1),
                precision=tp / max(tp + fp, 1), accuracy=(tp + tn) / max(tp + tn + fp + fn, 1),
                f1=2 * tp / max(2 * tp + fp + fn, 1))


def sliding_category(p, a):
    return np.where(p & a, 2, np.where(p, 0, np.where(a, 1, 3)))


def run(folds):
    """folds: list of dict(val=(score (N,C), y (N,C)), test=(score, y, extra)). Returns pooled test results."""
    thr = {c: [] for c in CLASSES}
    scores, ys, preds = [], [], []
    for f in folds:
        sv, yv = f["val"]
        st, yt = f["test"][:2]
        t = np.array([youden_threshold(sv[:, k], yv[:, k])[0] for k in range(len(CLASSES))])
        for k, c in enumerate(CLASSES):
            thr[c].append(t[k])
        scores.append(st)
        ys.append(yt)
        preds.append(st > t[None])
    S, Y, P = np.concatenate(scores), np.concatenate(ys), np.concatenate(preds)
    res = dict(n_test_frames=len(Y), per_class={})
    for k, c in enumerate(CLASSES):
        res["per_class"][c] = dict(auc=roc_auc(S[:, k], Y[:, k]), threshold_per_fold=[round(float(x), 4) for x in thr[c]],
                                   n_positive=int(Y[:, k].sum()), **binary_stats(P[:, k], Y[:, k]))
    gt_cat = sliding_category(Y[:, SL_P] == 1, Y[:, SL_A] == 1)
    pr_cat = sliding_category(P[:, SL_P], P[:, SL_A])
    cm = np.zeros((4, 4), int)
    np.add.at(cm, (gt_cat, pr_cat), 1)
    res["sliding_confusion"] = dict(rows_gt=CATS, cols_pred=CATS, matrix=cm.tolist(),
                                    accuracy=float(np.trace(cm) / cm.sum()))
    return res, S, Y, P


def load_seg(path, score="area", img_size_default=384):
    d = json.load(open(path))
    S2 = d.get("img_size", img_size_default) ** 2
    folds = []
    overlap = []
    for name in sorted(d["runs"]):
        r = d["runs"][name]
        def arr(sub):
            gt = np.array(r[sub]["gt_px"]); pr = np.array(r[sub]["pred_px"]); it = np.array(r[sub]["inter_px"])
            sc = 100.0 * pr / S2 if score == "area" else np.array(r[sub]["max_prob"])
            return sc, (gt > 0).astype(int), it, gt
        sv, yv, _, _ = arr("val")
        st, yt, it, gt = arr("test")
        folds.append(dict(name=name, val=(sv, yv), test=(st, yt)))
        overlap.append((it, gt))
    return folds, overlap


def load_cls(pattern):
    folds = []
    for p in sorted(glob.glob(pattern)):
        d = json.load(open(p))
        folds.append(dict(name=os.path.basename(os.path.dirname(p)),
                          val=(np.array(d["val"]["prob"]), np.array(d["val"]["label"])),
                          test=(np.array(d["test"]["prob"]), np.array(d["test"]["label"]))))
    return folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="")
    ap.add_argument("--cls", default="")
    ap.add_argument("--seg_score", choices=["area", "max_prob"], default="area",
                    help="A: predicted area in %% of the crop, or maximum probability")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    report = {}
    if args.seg:
        folds, overlap = load_seg(args.seg, args.seg_score)
        res, S, Y, P = run(folds)
        # detection with the teacher's overlap criterion: a GT-positive frame counts as found only if the
        # predicted mask covers >= X % of the GT mask
        it = np.concatenate([o[0] for o in overlap]); gt = np.concatenate([o[1] for o in overlap])
        cover = np.where(gt > 0, it / np.maximum(gt, 1), 0)
        res["overlap_criterion"] = {}
        for x in (0.01, 0.05, 0.10, 0.25, 0.50):
            found = P & (cover >= x)
            res["overlap_criterion"][f"{int(x * 100)}%"] = {
                c: round(float(found[:, k][Y[:, k] == 1].mean()), 3) if Y[:, k].sum() else None
                for k, c in enumerate(CLASSES)}
        # fixed thresholds (same for every fold), to show how sensitive the decision is to the threshold
        res["fixed_thresholds"] = {}
        for t in FIXED[args.seg_score]:
            res["fixed_thresholds"][str(t)] = {c: {k2: round(v2, 3) for k2, v2 in binary_stats(S[:, k] > t, Y[:, k]).items()
                                                   if k2 in ("sensitivity", "specificity", "precision", "f1")}
                                               for k, c in enumerate(CLASSES)}
        report["A_segmentation"] = res
        np.savez(os.path.join(args.out, "A_test_pooled.npz"), score=S, y=Y, pred=P)
    if args.cls:
        res, S, Y, P = run(load_cls(args.cls))
        report["B_classifier"] = res
        np.savez(os.path.join(args.out, "B_test_pooled.npz"), score=S, y=Y, pred=P)
    with open(os.path.join(args.out, "presence_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    for k, res in report.items():
        print(f"\n== {k}: {res['n_test_frames']} test frames (5 folds pooled)")
        print(f"{'class':20s} {'AUC':>6s} {'sens':>6s} {'spec':>6s} {'prec':>6s} {'F1':>6s}  thresholds per fold")
        for c, v in res["per_class"].items():
            a = "-" if v["auc"] is None else f"{v['auc']:.3f}"
            print(f"{c:20s} {a:>6s} {v['sensitivity']:6.3f} {v['specificity']:6.3f} {v['precision']:6.3f} "
                  f"{v['f1']:6.3f}  {v['threshold_per_fold']}")
        cm = res["sliding_confusion"]
        print("sliding confusion (rows = GT, cols = predicted):", CATS)
        for name, row in zip(CATS, cm["matrix"]):
            print(f"  {name:18s} {row}")
        print(f"  accuracy {cm['accuracy']:.3f}")
        for t, v in res.get("fixed_thresholds", {}).items():
            print(f"  fixed threshold > {t}: present {v['lungslidingpresent']}  absent {v['lungslidingabsent']}")
        if "overlap_criterion" in res:
            print("found share of GT-positive frames with overlap >= X:")
            for x, v in res["overlap_criterion"].items():
                print(f"  {x:4s} present {v['lungslidingpresent']}  absent {v['lungslidingabsent']}")


if __name__ == "__main__":
    main()
