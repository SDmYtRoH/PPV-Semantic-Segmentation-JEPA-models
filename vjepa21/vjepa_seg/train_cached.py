"""Stage 1 on cached encoder features: train only the decoder (linear probe or light DPT).

The saved head is the same module as in VJEPASeg, so stage 2 can start from it.
python -m vjepa_seg.train_cached --cache_dir .../cache/feats_vid16 --out_dir ... --decoder dpt
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .classes import CLASSES
from .data import IMAGENET_MEAN, IMAGENET_STD, logits_to_full_res
from .metrics import SegMeter
from .model import EMBED_DIM, VITB_HIER_LAYERS, DPTLiteDecoder, LinearSegHead
from .train_seg import dice_loss, print_per_class


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--decoder", choices=["linear", "dpt"], default="linear")
    p.add_argument("--feat_layers", default="last", help="linear: 'last' or comma list from 2,5,8,11 (dpt uses all 4)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--dice_weight", type=float, default=1.0)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--eval_every", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_preds", type=int, default=8)
    return p.parse_args()


class CachedDataset(torch.utils.data.Dataset):
    def __init__(self, cache_dir, split, layer_idx, flip=False):
        load = lambda name: np.load(os.path.join(cache_dir, f"{split}_{name}.npy"), mmap_mode="r")
        self.feats = load("feats")
        self.feats_flip = load("feats_flip") if flip else None
        self.image, self.mask = load("image"), load("mask")
        self.layer_idx = layer_idx
        self.shifts = torch.arange(len(CLASSES), dtype=torch.int32).view(-1, 1, 1)

    def __len__(self):
        return len(self.feats)

    def __getitem__(self, i):
        flip = self.feats_flip is not None and random.random() < 0.5
        src = self.feats_flip if flip else self.feats
        f = torch.from_numpy(np.ascontiguousarray(src[i, self.layer_idx]))
        img = torch.from_numpy(np.array(self.image[i]))
        m = torch.from_numpy(self.mask[i].astype(np.int32))
        mask = ((m.unsqueeze(0) >> self.shifts) & 1).to(torch.uint8)
        if flip:  # flipped tokens come from the flipped clip; flip the frame and masks to match
            img, mask = img.flip(-1), mask.flip(-1)
        return f, img, mask, i


def to_input(f, img, device):
    """fp16 features -> list of (B, D, h, w) float; uint8 frame -> ImageNet-normalised 3 channels."""
    f = f.to(device, non_blocking=True).float()
    x = img.to(device, non_blocking=True).float().div(255).unsqueeze(1).repeat(1, 3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return list(f.unbind(1)), (x - mean) / std


@torch.no_grad()
def evaluate(head, loader, device, threshold, meta=None, save_dir=None, save_n=0):
    head.eval()
    meter = SegMeter(CLASSES)
    saved = 0
    for f, img, mask, idx in loader:
        feats, x = to_input(f, img, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = head(feats, x)
        meter.update(logits.float().sigmoid() > threshold, mask.to(device) > 0)
        for b in range(logits.shape[0]):
            if saved >= save_n:
                break
            mt = meta[int(idx[b])]
            full = logits_to_full_res(logits[b], mt["box"], mt["orig_size"]).sigmoid() > threshold
            out = os.path.join(save_dir, mt["video"])
            os.makedirs(out, exist_ok=True)
            for c, name in enumerate(CLASSES):
                if full[c].any():
                    Image.fromarray(full[c].cpu().numpy().astype(np.uint8) * 255).save(
                        os.path.join(out, f"frame_{mt['frame']}_{name}_pred.png"))
            saved += 1
    return meter.summary()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda")
    with open(os.path.join(args.cache_dir, "info.json")) as fh:
        info = json.load(fh)

    if args.decoder == "dpt":
        feat_layers = VITB_HIER_LAYERS
    elif args.feat_layers == "last":
        feat_layers = [VITB_HIER_LAYERS[-1]]
    else:
        feat_layers = [int(x) for x in args.feat_layers.split(",")]
    layer_idx = [info["layers"].index(l) for l in feat_layers]
    head = (DPTLiteDecoder(EMBED_DIM, len(CLASSES)) if args.decoder == "dpt"
            else LinearSegHead(EMBED_DIM, len(feat_layers), len(CLASSES))).to(device)
    print(f"cache {args.cache_dir} (clip_len={info['args']['clip_len']}), decoder {args.decoder}, layers {feat_layers}, "
          f"{sum(p.numel() for p in head.parameters()) / 1e6:.3f}M params, n={info['n']}", flush=True)

    dl_kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True,
                 persistent_workers=args.num_workers > 0)
    train_dl = torch.utils.data.DataLoader(CachedDataset(args.cache_dir, "train", layer_idx, flip=True),
                                           shuffle=True, drop_last=True, **dl_kw)
    loaders = {s: torch.utils.data.DataLoader(CachedDataset(args.cache_dir, s, layer_idx), shuffle=False, **dl_kw)
               for s in ("val", "test") if info["n"].get(s)}
    metas = {}
    for s in loaders:
        with open(os.path.join(args.cache_dir, f"{s}_meta.json")) as fh:
            metas[s] = json.load(fh)

    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.wd)
    total_steps = args.epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.1)

    ckpt_common = dict(args=vars(args), classes=CLASSES, decoder=args.decoder, feat_layers=feat_layers,
                       clip_len=info["args"]["clip_len"], cache_dir=args.cache_dir, encoder=None)
    best, history = -1.0, []
    t_start = time.time()
    for epoch in range(args.epochs):
        head.train()
        t_ep, losses = time.time(), []
        for f, img, mask, _ in train_dl:
            feats, x = to_input(f, img, device)
            mask = mask.to(device, non_blocking=True).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = head(feats, x)
            logits = logits.float()
            loss = F.binary_cross_entropy_with_logits(logits, mask) + args.dice_weight * dice_loss(logits, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        rec = dict(epoch=epoch, train_loss=round(float(np.mean(losses)), 4), train_time_s=round(time.time() - t_ep, 1))
        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            res = evaluate(head, loaders["val"], device, args.threshold)
            rec["val"] = res["macro"]
            rec["val_dice_per_class"] = {k: v["dice_global"] for k, v in res["per_class"].items()}
            score = res["macro"]["dice_global"] or 0.0
            if score > best:
                best = score
                torch.save(dict(head=head.state_dict(), epoch=epoch, val_macro=res["macro"], **ckpt_common),
                           os.path.join(args.out_dir, "best.pt"))
        rec["epoch_time_s"] = round(time.time() - t_ep, 1)
        history.append(rec)
        print(json.dumps(rec), flush=True)
    torch.save(dict(head=head.state_dict(), epoch=args.epochs - 1, **ckpt_common), os.path.join(args.out_dir, "last.pt"))

    ckpt = torch.load(os.path.join(args.out_dir, "best.pt"), map_location=device, weights_only=False)
    head.load_state_dict(ckpt["head"])
    result = dict(best_epoch=ckpt["epoch"], train_time_total_s=round(time.time() - t_start, 1), history=history,
                  args=vars(args), clip_len=info["args"]["clip_len"])
    for s, dl in loaders.items():
        result[s] = evaluate(head, dl, device, args.threshold, metas[s], os.path.join(args.out_dir, f"pred_masks_{s}"),
                             args.save_preds)
        print_per_class(f"{s} (best epoch {ckpt['epoch']})", result[s])
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as fh:
        json.dump(result, fh, indent=2)


if __name__ == "__main__":
    main()
