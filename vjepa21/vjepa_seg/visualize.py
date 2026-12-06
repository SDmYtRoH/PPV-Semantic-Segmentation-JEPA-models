"""Out-of-fold predictions on whole test videos -> MP4 overlays + data for the local HTML viewer.

Every video is predicted by the CV model whose test fold contains it (the model never saw it).
Each frame is predicted exactly as in evaluation: a clip of --clip_len frames centred on it (edges repeated).

Outputs in --out_dir:
    mp4/<id>.mp4            left: frame + GT contours (nearest annotated frame within +-5), right: prediction;
                            below: per-class max probability over time (timeline) with a cursor
    viewer/index.html       open locally in a browser (no server needed)
    viewer/index.js         list of videos, classes, colours, per-video Dice
    viewer/videos/<id>.js   frames (JPEG) + packed masks (PNG) + probabilities, base64
    summary.json            selected videos, folds, per-video Dice

Run from the code root:
    python -m vjepa_seg.visualize --data_root ... --csv ... --vjepa_repo ... --ckpt ...
        --runs "outputs/v2_cv_auglora_f*_*/stage1" --out_dir outputs/vis_xxx
"""

import argparse
import base64
import glob
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from PIL import Image

from .data import CLASSES, IMAGENET_MEAN, IMAGENET_STD, SegDataset, build_index, crop_box
from .model import VJEPASeg, load_vjepa21

# fixed class colours (RGB), shared by MP4 and viewer
COLORS = {
    "lung": (66, 135, 245),
    "spleen": (171, 99, 250),
    "liver": (166, 86, 40),
    "aline": (0, 210, 210),
    "bline": (255, 215, 0),
    "lung_atelectasis": (255, 120, 40),
    "lungslidingabsent": (230, 30, 60),
    "lungslidingpresent": (40, 200, 80),
    "pleural_effusion": (255, 105, 200),
}
GT_HOLD = 5  # MP4: show the GT of the nearest annotated frame within +-GT_HOLD frames


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--vjepa_repo", required=True)
    p.add_argument("--ckpt", required=True, help="V-JEPA 2.1 weights (as in training)")
    p.add_argument("--runs", required=True, help="glob of CV run dirs with best.pt + split.json (one per fold)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--videos", default="", help="comma list of video names; empty = automatic selection")
    p.add_argument("--per_class", type=int, default=2, help="automatic selection: top videos per class")
    p.add_argument("--max_frames", type=int, default=1200, help="use at most this many frames per video")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--fps", type=float, default=20)
    return p.parse_args()


def load_runs(pattern):
    """{video: run_dir} for test videos, plus {run_dir: checkpoint}."""
    test_of, ckpts = {}, {}
    for run in sorted(glob.glob(pattern)):
        if not os.path.isfile(os.path.join(run, "best.pt")):
            continue
        with open(os.path.join(run, "split.json")) as f:
            for v in json.load(f)["test"]:
                assert v not in test_of, f"{v} is in the test set of two runs"
                test_of[v] = run
        ckpts[run] = torch.load(os.path.join(run, "best.pt"), map_location="cpu", weights_only=False)
    return test_of, ckpts


def select_videos(by_video, test_of, per_class):
    """For each class the test videos with most annotated frames of that class (each video once)."""
    chosen = []
    for c in CLASSES:
        counts = [(sum(any(m[0] == c for m in s["masks"]) for s in ss), v) for v, ss in by_video.items() if v in test_of]
        for n, v in sorted(counts, key=lambda x: (-x[0], x[1])):
            if len([1 for x in chosen if x[1] == c]) >= per_class:
                break
            if n > 0 and v not in [x[0] for x in chosen]:
                chosen.append((v, c))
    return chosen


def load_frames(video_dir, n, box, size):
    def one(i):
        im = Image.open(os.path.join(video_dir, f"frame_{i}.png")).convert("L").crop(box)
        return np.asarray(im.resize((size, size), Image.BILINEAR), dtype=np.uint8)
    with ThreadPoolExecutor(16) as ex:
        return np.stack(list(ex.map(one, range(n))))


@torch.no_grad()
def predict_video(model, frames, clip_len, batch_size, device):
    """frames (n, S, S) uint8 -> probabilities (n, C, S, S) float16 on CPU; one centred clip per frame."""
    n = frames.shape[0]
    g = torch.from_numpy(frames).to(device)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1, 1)
    target_t = clip_len // 2
    offs = torch.arange(clip_len, device=device) - target_t
    out = []
    for s in range(0, n, batch_size):
        centres = torch.arange(s, min(s + batch_size, n), device=device)
        idx = (centres[:, None] + offs[None]).clamp(0, n - 1)  # (B, T)
        video = (g[idx].float() / 255.0).unsqueeze(1).expand(-1, 3, -1, -1, -1)  # (B, 3, T, S, S)
        video = (video - mean) / std
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(video, target_t)
        out.append(logits.float().sigmoid().half().cpu())
    return torch.cat(out).numpy()


def pack_bits(mask):
    """(C, S, S) bool -> (low 8 classes as uint8, 9th class as uint8)."""
    low = np.zeros(mask.shape[1:], np.uint8)
    for c in range(min(8, mask.shape[0])):
        low |= mask[c].astype(np.uint8) << c
    high = mask[8].astype(np.uint8) if mask.shape[0] > 8 else np.zeros_like(low)
    return low, high


def dice_per_class(pred, gt):
    """Pixel Dice per class over the annotated frames of one video; None if the class is absent in both."""
    res = {}
    for c, name in enumerate(CLASSES):
        p, t = pred[:, c], gt[:, c]
        denom = p.sum() + t.sum()
        res[name] = None if denom == 0 else round(float(2 * (p & t).sum() / denom), 3)
    return res


def render_mp4(path, frames, pred, prob_max, gt_by_frame, title, fps):
    n, S, _ = frames.shape
    label_w, row_h, gap = 150, 12, 8
    width = 2 * S + gap
    tl_h = len(CLASSES) * row_h + 8
    height = 24 + S + 6 + tl_h
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    bgr = {c: COLORS[c][::-1] for c in CLASSES}

    # static timeline image: rows = classes, colour intensity = max probability, white dots = GT present
    tl_w = width - label_w
    tl = np.zeros((tl_h, width, 3), np.uint8)
    xs = np.linspace(0, n - 1, tl_w).round().astype(int)
    for c, name in enumerate(CLASSES):
        y0 = 4 + c * row_h
        cv2.putText(tl, name, (4, y0 + row_h - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, bgr[name], 1, cv2.LINE_AA)
        row = prob_max[xs, c][:, None] * np.array(bgr[name])[None]
        tl[y0:y0 + row_h - 2, label_w:] = row[None].astype(np.uint8)
        for f, g in gt_by_frame.items():
            if g[c].any():
                x = label_w + int(round(f / max(n - 1, 1) * (tl_w - 1)))
                cv2.circle(tl, (x, y0 + row_h // 2 - 1), 2, (255, 255, 255), -1)

    annotated = np.array(sorted(gt_by_frame))
    for i in range(n):
        img = cv2.cvtColor(frames[i], cv2.COLOR_GRAY2BGR)
        left, right = img.copy(), img.copy()
        # left: GT contours of the nearest annotated frame
        gt_txt = "GT: none nearby"
        if len(annotated):
            j = annotated[np.abs(annotated - i).argmin()]
            if abs(j - i) <= GT_HOLD:
                for c, name in enumerate(CLASSES):
                    m = gt_by_frame[j][c].astype(np.uint8)
                    if m.any():
                        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                        cv2.drawContours(left, cnts, -1, bgr[name], 2)
                gt_txt = f"GT: frame {j}" + ("" if j == i else f" ({j - i:+d})")
        # right: filled prediction + contour
        overlay = right.copy()
        for c, name in enumerate(CLASSES):
            m = pred[i, c].astype(np.uint8)
            if m.any():
                overlay[m > 0] = bgr[name]
                cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(right, cnts, -1, bgr[name], 1)
        right = cv2.addWeighted(overlay, 0.35, right, 0.65, 0)

        canvas = np.zeros((height, width, 3), np.uint8)
        canvas[24:24 + S, :S] = left
        canvas[24:24 + S, S + gap:] = right
        cv2.putText(canvas, f"{title}  frame {i}/{n - 1}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, gt_txt, (4, 24 + S - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, "prediction", (S + gap + 4, 24 + S - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        t = tl.copy()
        x = label_w + int(round(i / max(n - 1, 1) * (tl_w - 1)))
        cv2.line(t, (x, 0), (x, tl_h - 1), (255, 255, 255), 1)
        canvas[24 + S + 6:] = t
        vw.write(canvas)
    vw.release()


def b64(ext, img, *params):
    ok, buf = cv2.imencode(ext, img, list(params))
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def write_viewer_video(path, vid, frames, pred, prob_max, gt_by_frame):
    """Packed masks as lossless PNG (RGB): R = pred classes 0-7, G = GT classes 0-7, B = pred class 8 (1) | GT class 8 (2)."""
    jpgs, pngs = [], []
    for i in range(frames.shape[0]):
        jpgs.append(b64(".jpg", frames[i], cv2.IMWRITE_JPEG_QUALITY, 85))
        pl, ph = pack_bits(pred[i])
        if i in gt_by_frame:
            gl, gh = pack_bits(gt_by_frame[i])
        else:
            gl, gh = np.zeros_like(pl), np.zeros_like(ph)
        rgb = np.stack([pl, gl, ph | (gh << 1)], -1)
        pngs.append(b64(".png", rgb[..., ::-1]))  # cv2 writes BGR
    data = dict(frames=jpgs, masks=pngs, prob=np.round(prob_max, 2).tolist(), annotated=sorted(int(f) for f in gt_by_frame))
    with open(path, "w") as f:
        f.write(f"window.VIEWER_DATA = window.VIEWER_DATA || {{}};\nwindow.VIEWER_DATA[{json.dumps(vid)}] = ")
        json.dump(data, f, separators=(",", ":"))
        f.write(";\n")


def main():
    args = parse_args()
    device = torch.device("cuda")
    os.makedirs(os.path.join(args.out_dir, "mp4"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "viewer", "videos"), exist_ok=True)
    shutil.copy(os.path.join(os.path.dirname(__file__), "viewer.html"), os.path.join(args.out_dir, "viewer", "index.html"))

    samples, _ = build_index(args.data_root, args.csv)
    by_video = {}
    for s in samples:
        by_video.setdefault(s["video"], []).append(s)
    test_of, ckpts = load_runs(args.runs)
    print(f"{len(ckpts)} runs, {len(test_of)} test videos", flush=True)

    if args.videos:
        chosen = [(v, "") for v in args.videos.split(",")]
    else:
        chosen = select_videos(by_video, test_of, args.per_class)
    print("selected:", json.dumps(chosen, indent=1), flush=True)

    run_args = next(iter(ckpts.values()))["args"]
    clip_len, img_size = run_args["clip_len"], run_args["img_size"]
    encoder = load_vjepa21(args.vjepa_repo, args.ckpt, run_args.get("encoder", "vitb"))
    model = VJEPASeg(encoder, len(CLASSES), run_args["decoder"], None, 0,
                     run_args.get("lora_rank", 0), run_args.get("lora_alpha") or None).to(device).eval()
    loaded_run = None
    ds = SegDataset([], clip_len=clip_len, img_size=img_size)  # only for load_mask()

    index, summary = [], []
    for k, (video, why) in enumerate(chosen):
        run = test_of[video]
        if run != loaded_run:
            ck = ckpts[run]
            model.head.load_state_dict(ck["head"])
            if ck["encoder"] is not None:
                model.encoder.load_state_dict(ck["encoder"])
            loaded_run = run
        ann = sorted(by_video[video], key=lambda s: s["frame"])
        video_dir = os.path.dirname(ann[0]["frame_path"])
        n = min(ds.frame_index.num_frames(video_dir), args.max_frames)
        width, height = Image.open(os.path.join(video_dir, "frame_0.png")).size
        box = crop_box(ann[0]["usg_area"], width, height)

        frames = load_frames(video_dir, n, box, img_size)
        prob = predict_video(model, frames, clip_len, args.batch_size, device)  # (n, C, S, S)
        pred = prob > args.threshold
        prob_max = prob.reshape(n, len(CLASSES), -1).max(-1).astype(np.float32)
        gt_by_frame = {s["frame"]: ds.load_mask(s, box).numpy() > 0.5 for s in ann if s["frame"] < n}
        fr = sorted(gt_by_frame)
        dice = dice_per_class(pred[fr], np.stack([gt_by_frame[f] for f in fr])) if fr else {}

        vid = f"v{k:02d}"
        fold = os.path.basename(os.path.dirname(run.rstrip("/")))
        title = f"{vid} [{why or 'manual'}] {fold}"
        render_mp4(os.path.join(args.out_dir, "mp4", f"{vid}_{why or 'manual'}.mp4"), frames, pred, prob_max, gt_by_frame, title, args.fps)
        write_viewer_video(os.path.join(args.out_dir, "viewer", "videos", f"{vid}.js"), vid, frames, pred, prob_max, gt_by_frame)
        gt_classes = [c for c in CLASSES if any(g[CLASSES.index(c)].any() for g in gt_by_frame.values())]
        entry = dict(id=vid, video=video, selected_for=why, run=fold, n_frames=n, n_annotated=len(fr),
                     gt_classes=gt_classes, dice=dice)
        index.append(entry)
        summary.append(entry)
        print(json.dumps(entry), flush=True)

    with open(os.path.join(args.out_dir, "viewer", "index.js"), "w") as f:
        f.write("window.VIEWER_INDEX = ")
        json.dump(dict(classes=CLASSES, colors={c: list(v) for c, v in COLORS.items()}, threshold=args.threshold,
                       fps=args.fps, videos=index), f)
        f.write(";\n")
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(dict(runs=sorted(ckpts), videos=summary), f, indent=1)


if __name__ == "__main__":
    main()
