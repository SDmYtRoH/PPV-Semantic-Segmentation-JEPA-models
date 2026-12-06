"""Stage 1 cache: run the frozen V-JEPA 2.1 encoder once and store, per annotated frame,
the tokens of its temporal slot from layers 2/5/8/11 (fp16, 4 x 768 x 24 x 24), the
cropped target frame (uint8, 384 x 384), the masks (bit-packed uint16, bit c = class c)
and the crop metadata. For train, tokens of the horizontally flipped clip are stored too.

Output in --out_dir:  <split>_feats.npy, train_feats_flip.npy, <split>_image.npy,
<split>_mask.npy, <split>_meta.json, info.json
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from .classes import CLASSES
from .data import IMAGENET_MEAN, IMAGENET_STD, SegDataset, build_index, split_from_json
from .model import EMBED_DIM, PATCH, VITB_HIER_LAYERS, VJEPASeg, load_vjepa21_vitb


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--split_json", required=True)
    p.add_argument("--vjepa_repo", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--clip_len", type=int, default=16)
    p.add_argument("--frame_step", type=int, default=1)
    p.add_argument("--img_size", type=int, default=384)
    p.add_argument("--crop", choices=["usg", "none"], default="usg")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=24)
    p.add_argument("--limit", type=int, default=0, help="only the first N samples per split (smoke)")
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda")
    samples, _ = build_index(args.data_root, args.csv)
    splits = split_from_json(samples, args.split_json)
    encoder = load_vjepa21_vitb(args.vjepa_repo, args.ckpt)
    model = VJEPASeg(encoder, len(CLASSES), decoder="dpt").to(device).eval()  # out_layers = 2,5,8,11
    h = args.img_size // PATCH
    mean = torch.tensor(IMAGENET_MEAN[0], device=device)
    std = torch.tensor(IMAGENET_STD[0], device=device)
    bits = (2 ** torch.arange(len(CLASSES), device=device, dtype=torch.int32)).view(1, -1, 1, 1)

    info = dict(args=vars(args), classes=CLASSES, layers=VITB_HIER_LAYERS, n={})
    for split, ss in splits.items():
        if args.limit:
            ss = ss[:args.limit]
        n = len(ss)
        info["n"][split] = n
        if n == 0:
            continue
        shape = (n, len(VITB_HIER_LAYERS), EMBED_DIM, h, h)
        mm = lambda name, dt, shp: np.lib.format.open_memmap(os.path.join(args.out_dir, f"{split}_{name}.npy"), "w+", dt, shp)
        feats = mm("feats", np.float16, shape)
        feats_flip = mm("feats_flip", np.float16, shape) if split == "train" else None
        images = mm("image", np.uint8, (n, args.img_size, args.img_size))
        masks = mm("mask", np.uint16, (n, args.img_size, args.img_size))
        meta = []
        ds = SegDataset(ss, clip_len=args.clip_len, frame_step=args.frame_step, img_size=args.img_size, crop=args.crop)
        dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers,
                                         shuffle=False, pin_memory=True)
        t0, i = time.time(), 0
        for video, mask, target_t, m in dl:
            video = video.to(device, non_blocking=True)
            t = int(target_t[0])
            b = video.shape[0]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = torch.stack(model.features(video, t), dim=1)
                feats[i:i + b] = f.half().cpu().numpy()
                if feats_flip is not None:
                    ff = torch.stack(model.features(video.flip(-1), t), dim=1)
                    feats_flip[i:i + b] = ff.half().cpu().numpy()
            img = (video[:, 0, t] * std + mean).mul(255).round().clamp(0, 255).to(torch.uint8)
            images[i:i + b] = img.cpu().numpy()
            masks[i:i + b] = (mask.to(device).to(torch.int32) * bits).sum(1).to(torch.int32).cpu().numpy().astype(np.uint16)
            for k in range(b):
                meta.append(dict(video=m["video"][k], frame=int(m["frame"][k]), box=m["box"][k].tolist(),
                                 orig_size=m["orig_size"][k].tolist()))
            i += b
            if (i // b) % 50 == 0:
                print(f"  {split}: {i}/{n}  {i / (time.time() - t0):.1f} samples/s", flush=True)
        for arr in (feats, feats_flip, images, masks):
            if arr is not None:
                arr.flush()
        with open(os.path.join(args.out_dir, f"{split}_meta.json"), "w") as fh:
            json.dump(meta, fh)
        print(f"{split}: {n} samples in {time.time() - t0:.0f}s", flush=True)
    with open(os.path.join(args.out_dir, "info.json"), "w") as fh:
        json.dump(info, fh, indent=1)


if __name__ == "__main__":
    main()
