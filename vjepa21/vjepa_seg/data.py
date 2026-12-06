"""APVV_Lung: index of annotated frames + PyTorch dataset for segmentation.

Expected layout (same as revision_8 after unzipping):
    <data_root>/frames_label_full_final_all.csv
    <data_root>/video_frames/<video>/frame_<N>.png
    <data_root>/video_masks/<video>/frame_<N>_<class>_<ID>.png   (one binary PNG per polygon)
"""

import csv
import json
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .classes import CLASSES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _usg_area(row):
    try:
        return tuple(float(row[f"frame_usg_area_idx_{i}"]) for i in range(4))
    except (KeyError, ValueError):
        return None


def build_index(data_root, csv_path, classes=CLASSES):
    """One sample per annotated frame; polygons of the same frame are grouped.

    data_root holds the unzipped video_frames/ and video_masks/; paths in the CSV are relative to it.
    Rows whose frame/mask file is missing on disk are skipped (minidataset = subset of the CSV).
    """
    frames = {}
    n_skipped = 0
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            if r["type"] != "polygon" or r["polygon_label"] not in classes:
                continue
            frame_path = os.path.join(data_root, r["frame_path"].lstrip("/"))
            mask_path = os.path.join(data_root, r["mask_path"].lstrip("/"))
            if not (os.path.isfile(frame_path) and os.path.isfile(mask_path)):
                n_skipped += 1
                continue
            key = (r["name_cvat"], int(r["frame"]))
            s = frames.setdefault(key, dict(
                video=r["name_cvat"],
                frame=int(r["frame"]),
                frame_path=frame_path,
                usg_area=_usg_area(r),
                masks=[],
            ))
            s["masks"].append((r["polygon_label"], mask_path))
    samples = sorted(frames.values(), key=lambda s: (s["video"], s["frame"]))
    return samples, n_skipped


def split_samples(samples, val_frac=0.2, seed=0, min_videos_for_video_split=5):
    """Split by video (no leakage). With too few videos falls back to a temporal split
    inside each video (last frames -> val), which leaks and is only meant for smoke tests."""
    videos = sorted({s["video"] for s in samples})
    if len(videos) >= min_videos_for_video_split:
        rng = random.Random(seed)
        shuffled = videos[:]
        rng.shuffle(shuffled)
        val_videos = set(shuffled[:max(1, round(len(videos) * val_frac))])
        train = [s for s in samples if s["video"] not in val_videos]
        val = [s for s in samples if s["video"] in val_videos]
        return train, val, "video"
    train, val = [], []
    for v in videos:
        vs = [s for s in samples if s["video"] == v]
        cut = int(len(vs) * (1 - val_frac))
        train += vs[:cut]
        val += vs[cut:]
    return train, val, "temporal"


def split_from_json(samples, json_path, val_frac=0.15, seed=0):
    """Video-level split from a fold file: [{"name": <video>, "subset": "train"|"val"|"test", ...}].
    Videos missing from the file are dropped. Without a "val" subset, val videos are taken from train."""
    with open(json_path) as f:
        subset_of = {e["name"]: e["subset"] for e in json.load(f)}
    splits = {"train": [], "val": [], "test": []}
    for s in samples:
        sub = subset_of.get(s["video"])
        if sub in splits:
            splits[sub].append(s)
    if not splits["val"]:
        videos = sorted({s["video"] for s in splits["train"]})
        random.Random(seed).shuffle(videos)
        val_videos = set(videos[:max(1, round(len(videos) * val_frac))])
        splits["val"] = [s for s in splits["train"] if s["video"] in val_videos]
        splits["train"] = [s for s in splits["train"] if s["video"] not in val_videos]
    return splits


def crop_box(usg_area, width, height, margin=1.3):
    """Square crop around the ultrasound sector.

    usg_area = (y0, y1, x0, x1): y-range of the scan area and the x-range of its top part.
    margin=1.3 keeps 99.6% of polygons fully inside the crop (checked on the full CSV).
    """
    if usg_area is None:
        return 0, 0, width, height
    y0, y1, xa, xb = usg_area
    # a few frames (4 of 8286) carry broken areas, e.g. y0 > image height: use the whole frame
    if not (0 <= y0 < y1 <= height + 1 and y1 - y0 >= 0.25 * height and 0 <= xa < xb <= width + 1):
        return 0, 0, width, height
    side = int(round(min(margin * (y1 - y0), width, height)))
    cx, cy = (xa + xb) / 2, (y0 + y1) / 2
    left = int(round(min(max(cx - side / 2, 0), width - side)))
    top = int(round(min(max(cy - side / 2, 0), height - side)))
    return left, top, left + side, top + side


class FrameIndex:
    """Number of extracted frames per video (frame_0.png .. frame_{n-1}.png)."""

    def __init__(self):
        self._n = {}

    def num_frames(self, video_dir):
        if video_dir not in self._n:
            self._n[video_dir] = sum(1 for f in os.listdir(video_dir) if f.startswith("frame_") and f.endswith(".png"))
        return self._n[video_dir]


class SegDataset(torch.utils.data.Dataset):
    """Returns a clip centred on the annotated frame and its multi-label mask.

    video: float tensor (3, T, S, S), ImageNet-normalised (grayscale repeated to 3 channels)
    mask:  float tensor (C, S, S) in {0, 1}; a pixel may belong to several classes
    target_t: index of the annotated frame inside the clip

    aug=True (training): ultrasound-safe augmentation, identical for all frames of the clip and the masks:
    random scale (+-15%) and shift (+-8%) of the crop box, brightness/contrast/gamma jitter. No noise and no
    vertical flip (they hurt in ultrasound benchmarks, see docs/literature_vjepa_segmentation.md).

    extra_targets > 0 (training): also supervise other annotated frames of the same video that fall
    inside the clip (annotations are on ~every 10th frame). Then mask is (1 + extra_targets, C, S, S) and
    target_t is a LongTensor of clip positions, the centre first, padded with -1.
    """

    def __init__(self, samples, clip_len=16, frame_step=1, img_size=384, classes=CLASSES,
                 crop="usg", crop_margin=1.3, hflip=False, extra_targets=0, aug=False):
        self.samples = samples
        self.clip_len = clip_len
        self.frame_step = frame_step
        self.img_size = img_size
        self.classes = classes
        self.crop = crop
        self.crop_margin = crop_margin
        self.hflip = hflip
        self.extra_targets = extra_targets
        self.aug = aug
        self.by_video = {}
        for smp in samples:
            self.by_video.setdefault(smp["video"], {})[smp["frame"]] = smp
        self.frame_index = FrameIndex()
        self.mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(3, 1, 1, 1)

    def __len__(self):
        return len(self.samples)

    def clip_indices(self, s):
        video_dir = os.path.dirname(s["frame_path"])
        n = self.frame_index.num_frames(video_dir)
        target_t = self.clip_len // 2
        idx = [s["frame"] + (t - target_t) * self.frame_step for t in range(self.clip_len)]
        idx = [min(max(i, 0), n - 1) for i in idx]  # repeat edge frames
        return video_dir, idx, target_t

    def extra_positions(self, s, idx, target_t):
        """Clip positions of other annotated frames of the same video (nearest to the centre first)."""
        annotated = self.by_video.get(s["video"], {})
        pos = {}
        for t, fi in enumerate(idx):
            if t != target_t and fi != s["frame"] and fi in annotated and fi not in pos:
                pos[fi] = t
        return sorted(pos.items(), key=lambda kv: abs(kv[1] - target_t))[:self.extra_targets]

    def load_mask(self, s, box):
        mask = torch.zeros(len(self.classes), self.img_size, self.img_size)
        for cls, path in s["masks"]:
            m = Image.open(path).convert("L").crop(box).resize((self.img_size, self.img_size), Image.NEAREST)
            m = torch.from_numpy(np.asarray(m) > 127)
            c = self.classes.index(cls)
            mask[c] = torch.maximum(mask[c], m.float())
        return mask

    def get_box(self, s, width, height):
        if self.crop == "usg":
            return crop_box(s["usg_area"], width, height, self.crop_margin)
        return 0, 0, width, height

    def __getitem__(self, i):
        s = self.samples[i]
        video_dir, idx, target_t = self.clip_indices(s)
        first = Image.open(os.path.join(video_dir, f"frame_{idx[0]}.png"))
        width, height = first.size
        box = self.get_box(s, width, height)
        if self.aug:
            box = jitter_box(box)

        frames = []
        for fi in idx:
            im = Image.open(os.path.join(video_dir, f"frame_{fi}.png")).convert("L").crop(box)
            im = im.resize((self.img_size, self.img_size), Image.BILINEAR)
            frames.append(torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0))
        video = torch.stack(frames, 0).unsqueeze(0).repeat(3, 1, 1, 1)  # (3, T, S, S)
        if self.aug:
            video = jitter_intensity(video)
        video = (video - self.mean) / self.std

        mask = self.load_mask(s, box)
        if self.extra_targets:
            extra = self.extra_positions(s, idx, target_t)
            masks = torch.zeros(1 + self.extra_targets, *mask.shape)
            ts = torch.full((1 + self.extra_targets,), -1, dtype=torch.long)
            masks[0], ts[0] = mask, target_t
            for k, (fi, t) in enumerate(extra, start=1):
                masks[k], ts[k] = self.load_mask(self.by_video[s["video"]][fi], box), t
            mask, target_t = masks, ts

        if self.hflip and random.random() < 0.5:
            video = video.flip(-1)
            mask = mask.flip(-1)

        meta = dict(video=s["video"], frame=s["frame"], box=torch.tensor(box), orig_size=torch.tensor([height, width]))
        return video, mask, target_t, meta


def jitter_box(box, scale=0.15, shift=0.08):
    """Random scale/shift of the square crop box; parts outside the frame become black (PIL crop pads)."""
    left, top, right, bottom = box
    side = right - left
    new = side * random.uniform(1 - scale, 1 + scale)
    cx = (left + right) / 2 + random.uniform(-shift, shift) * side
    cy = (top + bottom) / 2 + random.uniform(-shift, shift) * side
    return (int(round(cx - new / 2)), int(round(cy - new / 2)), int(round(cx + new / 2)), int(round(cy + new / 2)))


def jitter_intensity(video, brightness=0.1, contrast=0.2, gamma=0.25):
    """Same brightness/contrast/gamma change for every frame of the clip; video in [0, 1]."""
    c = random.uniform(1 - contrast, 1 + contrast)
    b = random.uniform(-brightness, brightness)
    g = math.exp(random.uniform(-gamma, gamma))
    return ((video - 0.5) * c + 0.5 + b).clamp(0, 1) ** g


def logits_to_full_res(logits, box, orig_size):
    """Map head logits (C, h, w) of the crop back to the original frame -> (C, H, W) logits.
    Pixels outside the crop get a very negative logit (= background)."""
    left, top, right, bottom = [int(v) for v in box]
    H, W = [int(v) for v in orig_size]
    crop = F.interpolate(logits[None].float(), size=(bottom - top, right - left), mode="bilinear", align_corners=False)[0]
    full = torch.full((logits.shape[0], H, W), -1e4, dtype=crop.dtype, device=crop.device)
    full[:, top:bottom, left:right] = crop
    return full
