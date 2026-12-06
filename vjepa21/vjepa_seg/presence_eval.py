"""Per-frame statistics of a segmentation model, used to turn segmentation into presence classification.

For every val and test frame of each CV run (best.pt + split.json) and every class: GT pixels, predicted pixels
(prob > 0.5), their intersection and the maximum probability. Thresholds are chosen later on val
(scripts/presence_analysis.py). Run from the code root:
    python -m vjepa_seg.presence_eval --data_root ... --csv ... --vjepa_repo ... --ckpt ... --runs "<glob>" --out ...
"""

import argparse
import glob
import json
import os

import numpy as np
import torch

from .data import CLASSES, SegDataset, build_index
from .model import VJEPASeg, load_vjepa21


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--vjepa_repo", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--runs", required=True, help="glob of CV run dirs with best.pt + split.json")
    p.add_argument("--out", required=True, help="output json")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=15)
    return p.parse_args()


@torch.no_grad()
def frame_stats(model, loader, device, target_t):
    rows = dict(video=[], frame=[], gt_px=[], pred_px=[], inter_px=[], max_prob=[])
    for video, mask, _, meta in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prob = model(video.to(device, non_blocking=True), target_t).float().sigmoid()
        gt = mask.to(device) > 0.5
        pred = prob > 0.5
        rows["gt_px"] += gt.flatten(2).sum(-1).tolist()
        rows["pred_px"] += pred.flatten(2).sum(-1).tolist()
        rows["inter_px"] += (gt & pred).flatten(2).sum(-1).tolist()
        rows["max_prob"] += prob.flatten(2).amax(-1).round(decimals=4).tolist()
        rows["video"] += list(meta["video"])
        rows["frame"] += [int(f) for f in meta["frame"]]
    return rows


def main():
    args = parse_args()
    device = torch.device("cuda")
    samples, _ = build_index(args.data_root, args.csv)
    runs = sorted(r for r in glob.glob(args.runs) if os.path.isfile(os.path.join(r, "best.pt")))
    ckpts = {r: torch.load(os.path.join(r, "best.pt"), map_location="cpu", weights_only=False) for r in runs}
    a = next(iter(ckpts.values()))["args"]
    encoder = load_vjepa21(args.vjepa_repo, args.ckpt, a.get("encoder", "vitb"))
    model = VJEPASeg(encoder, len(CLASSES), a["decoder"], None, 0, a.get("lora_rank", 0),
                     a.get("lora_alpha") or None).to(device).eval()
    ds_kw = dict(clip_len=a["clip_len"], img_size=a["img_size"])
    out = dict(classes=CLASSES, img_size=a["img_size"], runs={})
    for r in runs:
        ck = ckpts[r]
        model.head.load_state_dict(ck["head"])
        if ck["encoder"] is not None:
            model.encoder.load_state_dict(ck["encoder"])
        with open(os.path.join(r, "split.json")) as f:
            split = json.load(f)
        name = os.path.basename(os.path.dirname(r.rstrip("/")))
        out["runs"][name] = {}
        for subset in ("val", "test"):
            vids = set(split[subset])
            ss = [s for s in samples if s["video"] in vids]
            dl = torch.utils.data.DataLoader(SegDataset(ss, **ds_kw), batch_size=args.batch_size,
                                             num_workers=args.num_workers, shuffle=False, pin_memory=True)
            out["runs"][name][subset] = frame_stats(model, dl, device, a["clip_len"] // 2)
            print(f"{name} {subset}: {len(ss)} frames", flush=True)
    with open(args.out, "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
