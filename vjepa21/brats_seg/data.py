"""BraTS FLAIR volumes as "videos": a clip of consecutive axial slices centred on the target slice.

Arrays from brats_seg/prepare.py: img/<case>.npy, seg/<case>.npy, uint8 (Z, H, W) = (182, 182, 218).
Targets are the standard BraTS regions as independent sigmoid channels:
    WT whole tumour (labels 1, 2, 3), TC tumour core (1, 3), ET enhancing tumour (3), RC resection cavity (4).
"""

import json
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from vjepa_seg.data import IMAGENET_MEAN, IMAGENET_STD, jitter_intensity

REGIONS = ["WT", "TC", "ET", "RC"]
REGION_LABELS = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,), "RC": (4,)}


def load_split(path, subset):
    with open(path) as f:
        return sorted(e["name"] for e in json.load(f) if e["subset"] == subset)


def regions(seg):
    """uint8 labels (..., H, W) -> bool (..., R, H, W)."""
    return np.stack([np.isin(seg, REGION_LABELS[r]) for r in REGIONS], axis=-3)


class BratsClips(torch.utils.data.Dataset):
    """items: list of (case, z). Returns video (3, T, S, S) ImageNet-normalised, mask (R, S, S), target_t, meta.

    Slices are zero-padded to a square (182x218 -> 218x218) and resized to img_size. aug=True: random scale
    (+-15%), shift (+-8%) and rotation (+-10 deg), the same for every slice of the clip and the mask; intensity
    jitter as in the ultrasound task; left-right flip.
    """

    def __init__(self, root, items, clip_len=32, img_size=384, aug=False, hflip=False):
        self.root, self.items = root, items
        self.clip_len, self.img_size, self.aug, self.hflip = clip_len, img_size, aug, hflip
        self.mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(3, 1, 1, 1)
        self._cache = {}

    def __len__(self):
        return len(self.items)

    def arrays(self, case):
        if case not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[case] = (np.load(os.path.join(self.root, "img", f"{case}.npy"), mmap_mode="r"),
                                 np.load(os.path.join(self.root, "seg", f"{case}.npy"), mmap_mode="r"))
        return self._cache[case]

    def __getitem__(self, i):
        case, z = self.items[i]
        img, seg = self.arrays(case)
        Z, H, W = img.shape
        t0 = self.clip_len // 2
        idx = np.clip(np.arange(self.clip_len) - t0 + z, 0, Z - 1)
        video = torch.from_numpy(np.asarray(img[idx], dtype=np.float32) / 255.0)  # (T, H, W)
        mask = torch.from_numpy(regions(np.asarray(seg[z]))).float()  # (R, H, W)
        side = max(H, W)
        pad = ((side - W) // 2, side - W - (side - W) // 2, (side - H) // 2, side - H - (side - H) // 2)
        video, mask = F.pad(video, pad), F.pad(mask, pad)
        S = self.img_size
        video = F.interpolate(video[None], size=(S, S), mode="bilinear", align_corners=False)[0]
        mask = F.interpolate(mask[None], size=(S, S), mode="nearest")[0]
        if self.aug:
            s = random.uniform(0.85, 1.15)
            a = math.radians(random.uniform(-10, 10))
            tx, ty = random.uniform(-0.08, 0.08) * 2, random.uniform(-0.08, 0.08) * 2
            theta = torch.tensor([[math.cos(a) / s, -math.sin(a) / s, tx], [math.sin(a) / s, math.cos(a) / s, ty]])[None]
            grid = F.affine_grid(theta, (1, 1, S, S), align_corners=False)
            video = F.grid_sample(video[:, None], grid.expand(video.shape[0], -1, -1, -1), align_corners=False)[:, 0]
            mask = F.grid_sample(mask[:, None], grid.expand(mask.shape[0], -1, -1, -1), mode="nearest",
                                 align_corners=False)[:, 0]
            video = jitter_intensity(video)
        if self.hflip and random.random() < 0.5:
            video, mask = video.flip(-1), mask.flip(-1)
        video = video[None].repeat(3, 1, 1, 1)  # (3, T, S, S)
        video = (video - self.mean) / self.std
        return video, mask, t0, dict(case=case, z=z, pad=torch.tensor(pad), orig=torch.tensor([H, W]))


def train_items(cases, info, per_case, rng):
    """Slices for one epoch: per case half from the tumour z-range (if any), the rest from the brain z-range."""
    items = []
    for c in cases:
        b0, b1 = info[c]["brain_z"]
        tz = info[c]["tumour_z"]
        for k in range(per_case):
            if tz is not None and k < per_case // 2:
                items.append((c, rng.randint(tz[0], tz[1])))
            else:
                items.append((c, rng.randint(b0, b1)))
    return items


def eval_items(cases, info, stride=1):
    """All brain slices (every stride-th) of each case."""
    return [(c, z) for c in cases for z in range(info[c]["brain_z"][0], info[c]["brain_z"][1] + 1, stride)]


def logits_to_orig(logits, pad, orig):
    """(R, S, S) logits of the padded square -> (R, H, W) of the original slice."""
    left, right, top, bottom = [int(v) for v in pad]
    H, W = [int(v) for v in orig]
    side = max(H, W)
    x = F.interpolate(logits[None].float(), size=(side, side), mode="bilinear", align_corners=False)[0]
    return x[:, top:top + H, left:left + W]
