"""Test-set predictions of a BraTS run -> MP4 overlays + data for the local HTML viewer (brats_seg/viewer.html).

Uses the predictions saved by brats_seg/train.py (test_preds/<case>.npz, every slice), so no GPU is needed.
Axial slices of one scan are shown as the frames of a video (the same way the model sees them).
Display orientation from the NIfTI affine (x: patient right -> left, y: posterior -> anterior): radiological
view, anterior at the top, patient's right on the image's left.

Outputs in --out_dir:
    mp4/<id>_<case>.mp4      left: FLAIR + GT contours, right: prediction; below: per-region area timeline
    viewer/index.html        open locally in a browser (no server needed)
    viewer/index.js          list of scans, regions, colours, per-scan 3D Dice
    viewer/videos/<id>.js    slices (JPEG) + packed masks (PNG) + per-slice predicted area, base64
    summary.json             selected scans and their Dice

Run from the code root:
    python -m brats_seg.visualize --root /mnt/scratch/.../brats --split_json splits/brats_patient_70_15_15.json
        --run_dir outputs/brats_auglora_140437 --out_dir outputs/vis_brats_xxx
"""

import argparse
import base64
import json
import os
import shutil

import cv2
import numpy as np

from .data import REGIONS, regions

COLORS = {"WT": (255, 215, 0), "TC": (255, 120, 40), "ET": (230, 30, 60), "RC": (66, 135, 245)}
NAMES = {"WT": "whole tumour", "TC": "tumour core", "ET": "enhancing tumour", "RC": "resection cavity"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="output of brats_seg/prepare.py (img/, seg/, cases.json)")
    p.add_argument("--split_json", required=True)
    p.add_argument("--run_dir", required=True, help="brats_seg/train.py output with metrics.json and test_preds/")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--cases", default="", help="comma list of test cases; empty = automatic selection")
    p.add_argument("--n_cases", type=int, default=16)
    p.add_argument("--img_size", type=int, default=384)
    p.add_argument("--fps", type=float, default=8)
    return p.parse_args()


def select_cases(per_case, split, n):
    """n test scans spread evenly over the range of mean WT/TC/ET Dice (best to worst), at most one per patient."""
    patient = {e["name"]: e["patient"] for e in split}
    score = sorted(((float(np.mean(d[:3])), c) for c, d in per_case.items()), reverse=True)
    chosen, seen = [], set()
    for q in np.linspace(0, len(score) - 1, n * 3).round().astype(int):
        s, c = score[q]
        if patient[c] in seen or c in [x[0] for x in chosen]:
            continue
        chosen.append((c, s))
        seen.add(patient[c])
    step = len(chosen) / n
    return [chosen[int(i * step)] for i in range(n)] if len(chosen) > n else chosen


def to_display(a, size, interp):
    """(..., X, Y) slice(s) -> (..., size, size): rows = anterior at the top, padded to a square, resized."""
    a = np.swapaxes(a, -1, -2)[..., ::-1, :]  # (..., Y, X), anterior up
    Y, X = a.shape[-2:]
    side = max(X, Y)
    t, l = (side - Y) // 2, (side - X) // 2
    pad = [(0, 0)] * (a.ndim - 2) + [(t, side - Y - t), (l, side - X - l)]
    a = np.pad(a, pad)
    flat = a.reshape(-1, side, side)
    out = np.stack([cv2.resize(np.ascontiguousarray(x), (size, size), interpolation=interp) for x in flat])
    return out.reshape(a.shape[:-2] + (size, size))


def dice3d(pred, gt):
    """Per region 3D Dice over the shown slices; None if the region is empty in both."""
    res = {}
    for k, r in enumerate(REGIONS):
        p, t = pred[:, k], gt[:, k]
        denom = int(p.sum()) + int(t.sum())
        res[r] = None if denom == 0 else round(float(2 * (p & t).sum() / denom), 3)
    return res


def bits(m):
    """(Z, R, S, S) bool -> (Z, S, S) uint8, bit k = region k."""
    out = np.zeros(m.shape[:1] + m.shape[2:], np.uint8)
    for k in range(m.shape[1]):
        out |= m[:, k].astype(np.uint8) << k
    return out


def b64(ext, img, *params):
    ok, buf = cv2.imencode(ext, img, list(params))
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def render_mp4(path, frames, pred, gt, area, title, fps, z0):
    n, S, _ = frames.shape
    label_w, row_h, gap = 150, 14, 8
    width = 2 * S + gap
    tl_h = len(REGIONS) * row_h + 8
    height = 24 + S + 6 + tl_h
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    bgr = {r: COLORS[r][::-1] for r in REGIONS}
    tl_w = width - label_w
    tl = np.zeros((tl_h, width, 3), np.uint8)
    xs = np.linspace(0, n - 1, tl_w).round().astype(int)
    for k, r in enumerate(REGIONS):
        y0 = 4 + k * row_h
        cv2.putText(tl, f"{r} {NAMES[r]}", (4, y0 + row_h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, bgr[r], 1, cv2.LINE_AA)
        tl[y0:y0 + row_h - 2, label_w:] = (area[xs, k][:, None] * np.array(bgr[r])[None]).astype(np.uint8)[None]
        for x in np.where(gt[xs, k].any((-1, -2)))[0]:
            tl[y0 + row_h // 2 - 2:y0 + row_h // 2, label_w + x] = 255
    for i in range(n):
        img = cv2.cvtColor(frames[i], cv2.COLOR_GRAY2BGR)
        left, right = img.copy(), img.copy()
        overlay = right.copy()
        for k, r in enumerate(REGIONS):
            g = gt[i, k].astype(np.uint8)
            if g.any():
                cnts, _ = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(left, cnts, -1, bgr[r], 2)
            m = pred[i, k].astype(np.uint8)
            if m.any():
                overlay[m > 0] = bgr[r]
                cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(right, cnts, -1, bgr[r], 1)
        right = cv2.addWeighted(overlay, 0.35, right, 0.65, 0)
        canvas = np.zeros((height, width, 3), np.uint8)
        canvas[24:24 + S, :S] = left
        canvas[24:24 + S, S + gap:] = right
        txt = (255, 255, 255)
        cv2.putText(canvas, f"{title}  slice {z0 + i}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, txt, 1, cv2.LINE_AA)
        cv2.putText(canvas, "ground truth", (4, 24 + S - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, txt, 1, cv2.LINE_AA)
        cv2.putText(canvas, "prediction", (S + gap + 4, 24 + S - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, txt, 1, cv2.LINE_AA)
        t = tl.copy()
        x = label_w + int(round(i / max(n - 1, 1) * (tl_w - 1)))
        cv2.line(t, (x, 0), (x, tl_h - 1), txt, 1)
        canvas[24 + S + 6:] = t
        vw.write(canvas)
    vw.release()


def main():
    args = parse_args()
    S = args.img_size
    os.makedirs(os.path.join(args.out_dir, "mp4"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "viewer", "videos"), exist_ok=True)
    shutil.copy(os.path.join(os.path.dirname(__file__), "viewer.html"), os.path.join(args.out_dir, "viewer", "index.html"))
    with open(os.path.join(args.root, "cases.json")) as f:
        info = json.load(f)
    with open(args.split_json) as f:
        split = [e for e in json.load(f) if e["subset"] == "test"]
    with open(os.path.join(args.run_dir, "metrics.json")) as f:
        metrics = json.load(f)
    per_case = metrics["test"]["per_case"]  # case -> Dice [WT, TC, ET, RC, ANY]
    glioma = {e["name"]: e.get("glioma", "") for e in split}

    if args.cases:
        chosen = [(c, float(np.mean(per_case[c][:3]))) for c in args.cases.split(",")]
    else:
        chosen = select_cases(per_case, split, args.n_cases)
    print("selected:", json.dumps(chosen, indent=1), flush=True)

    index = []
    for k, (case, score) in enumerate(chosen):
        z0, z1 = info[case]["brain_z"]
        img = np.load(os.path.join(args.root, "img", f"{case}.npy"))[z0:z1 + 1]  # (Z, X, Y)
        seg = np.load(os.path.join(args.root, "seg", f"{case}.npy"))[z0:z1 + 1]
        pb = np.load(os.path.join(args.run_dir, "test_preds", f"{case}.npz"))["pred_bits"][z0:z1 + 1]
        pred_o = np.stack([(pb >> r) & 1 for r in range(len(REGIONS))], 1).astype(bool)  # (Z, R, X, Y)
        gt_o = regions(seg)
        dice = dice3d(pred_o, gt_o)
        frames = to_display(img, S, cv2.INTER_LINEAR)
        pred = to_display(pred_o.astype(np.uint8), S, cv2.INTER_NEAREST) > 0
        gt = to_display(gt_o.astype(np.uint8), S, cv2.INTER_NEAREST) > 0
        n = len(frames)
        # timeline: predicted area per slice, relative to the largest slice of that region in this scan
        area = pred_o.reshape(n, len(REGIONS), -1).sum(-1).astype(np.float32)
        area = area / np.maximum(area.max(0, keepdims=True), 1)
        focus = [i for i in range(n) if pred[i].any() or gt[i].any()]

        vid = f"b{k:02d}"
        render_mp4(os.path.join(args.out_dir, "mp4", f"{vid}_{case}.mp4"), frames, pred, gt, area,
                   f"{vid} {case}", args.fps, z0)
        pbits, gbits = bits(pred), bits(gt)
        data = dict(frames=[b64(".jpg", f, cv2.IMWRITE_JPEG_QUALITY, 90) for f in frames],
                    masks=[b64(".png", np.stack([np.zeros_like(p), g, p], -1)) for p, g in zip(pbits, gbits)],
                    prob=np.round(area, 2).tolist(), annotated=list(range(n)), focus=focus, z0=int(z0))
        with open(os.path.join(args.out_dir, "viewer", "videos", f"{vid}.js"), "w") as f:
            f.write(f"window.VIEWER_DATA = window.VIEWER_DATA || {{}};\nwindow.VIEWER_DATA[{json.dumps(vid)}] = ")
            json.dump(data, f, separators=(",", ":"))
            f.write(";\n")
        entry = dict(id=vid, case=case, glioma=glioma.get(case, ""), n_frames=n, z_range=[int(z0), int(z1)],
                     n_tumour_slices=int(gt[:, 0].any((-1, -2)).sum()), mean_wt_tc_et=round(score, 3),
                     gt_classes=[r for i, r in enumerate(REGIONS) if gt_o[:, i].any()], dice=dice,
                     dice_brats=dict(zip(REGIONS + ["ANY"], per_case[case])))
        index.append(entry)
        print(json.dumps(entry), flush=True)

    with open(os.path.join(args.out_dir, "viewer", "index.js"), "w") as f:
        f.write("window.VIEWER_INDEX = ")
        json.dump(dict(classes=REGIONS, names=NAMES, colors={c: list(v) for c, v in COLORS.items()}, fps=args.fps,
                       run=os.path.basename(args.run_dir.rstrip("/")), videos=index), f)
        f.write(";\n")
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(dict(run=args.run_dir, videos=index), f, indent=1)


if __name__ == "__main__":
    main()
