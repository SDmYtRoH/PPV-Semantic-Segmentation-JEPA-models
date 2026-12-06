"""Frame-level presence classification: V-JEPA 2.1 (frozen, optional LoRA) + attentive probe, 9 sigmoid outputs.

Label of a class = the annotated centre frame of the clip has a mask of that class (same frames and splits as
segmentation). Saves per-frame probabilities of val and test (preds.json); thresholds and confusion matrices are
chosen later from the val predictions (scripts/presence_analysis.py).
Run from the code root:  python -m vjepa_seg.train_cls --data_root ... --csv ... --split_json ... --out_dir ...
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import CLASSES, SegDataset, build_index, split_from_json
from .model import VJEPACls, load_vjepa21


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--split_json", required=True)
    p.add_argument("--vjepa_repo", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--encoder", choices=["vitb", "vitl"], default="vitb")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--clip_len", type=int, default=32)
    p.add_argument("--img_size", type=int, default=384)
    p.add_argument("--lora_rank", type=int, default=0)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-4, help="probe lr")
    p.add_argument("--backbone_lr", type=float, default=1e-4, help="LoRA lr")
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--num_workers", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--aug", action="store_true")
    p.add_argument("--smoke", action="store_true", help="48 frames per split, 1 epoch (pipeline check)")
    return p.parse_args()


def auc(scores, labels):
    """ROC AUC by ranks (Mann-Whitney); None if only one label value."""
    pos, neg = labels.sum(), (1 - labels).sum()
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks of ties
    s = scores[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    return float((ranks[labels == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels, videos, frames = [], [], [], []
    for video, mask, _, meta in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(video.to(device, non_blocking=True))
        probs.append(logits.float().sigmoid().cpu().numpy())
        labels.append((mask.flatten(2).amax(-1) > 0.5).numpy().astype(np.int8))
        videos += list(meta["video"])
        frames += [int(f) for f in meta["frame"]]
    return np.concatenate(probs), np.concatenate(labels), videos, frames


def summarize(probs, labels):
    per = {c: auc(probs[:, k], labels[:, k]) for k, c in enumerate(CLASSES)}
    vals = [v for v in per.values() if v is not None]
    return dict(macro_auc=float(np.mean(vals)) if vals else None, auc=per)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda")

    samples, _ = build_index(args.data_root, args.csv)
    splits = split_from_json(samples, args.split_json)
    if args.smoke:
        splits = {k: v[::max(1, len(v) // 48)][:48] for k, v in splits.items()}
        args.epochs = 1
    for k, ss in splits.items():
        print(f"{k}: {len(ss)} frames, {len({s['video'] for s in ss})} videos", flush=True)
    with open(os.path.join(args.out_dir, "split.json"), "w") as f:
        json.dump({k: sorted({s["video"] for s in ss}) for k, ss in splits.items()}, f, indent=1)

    ds_kw = dict(clip_len=args.clip_len, img_size=args.img_size)
    dl_kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True, persistent_workers=True)
    train_dl = torch.utils.data.DataLoader(SegDataset(splits["train"], hflip=True, aug=args.aug, **ds_kw),
                                           shuffle=True, drop_last=True, **dl_kw)
    val_dl = torch.utils.data.DataLoader(SegDataset(splits["val"], **ds_kw), shuffle=False, **dl_kw)
    test_dl = torch.utils.data.DataLoader(SegDataset(splits["test"], **ds_kw), shuffle=False, **dl_kw)

    encoder = load_vjepa21(args.vjepa_repo, args.ckpt, args.encoder)
    model = VJEPACls(encoder, len(CLASSES), args.lora_rank).to(device)
    groups = [dict(params=list(model.head.parameters()), lr=args.lr)]
    backbone = [p for p in model.encoder.parameters() if p.requires_grad]
    if backbone:
        groups.append(dict(params=backbone, lr=args.backbone_lr))
    print(f"trainable: head {sum(p.numel() for p in groups[0]['params']) / 1e6:.2f}M, "
          f"encoder {sum(p.numel() for p in backbone) / 1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(groups, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups],
                                                total_steps=args.epochs * len(train_dl), pct_start=0.1)

    best, history = -1.0, []
    best_path = os.path.join(args.out_dir, "best.pt")
    for epoch in range(args.epochs):
        model.train()
        t0, losses = time.time(), []
        for video, mask, _, _ in train_dl:
            target = (mask.flatten(2).amax(-1) > 0.5).float().to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(video.to(device, non_blocking=True))
            loss = F.binary_cross_entropy_with_logits(logits.float(), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        res = summarize(*predict(model, val_dl, device)[:2])
        rec = dict(epoch=epoch, train_loss=float(np.mean(losses)), epoch_time_s=round(time.time() - t0, 1), val=res)
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if (res["macro_auc"] or 0) > best:
            best = res["macro_auc"]
            torch.save(dict(head=model.head.state_dict(),
                            encoder=model.encoder.state_dict() if model.encoder_trainable else None,
                            args=vars(args), classes=CLASSES, epoch=epoch), best_path)

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.head.load_state_dict(ckpt["head"])
    if ckpt["encoder"] is not None:
        model.encoder.load_state_dict(ckpt["encoder"])
    result, preds = dict(best_epoch=ckpt["epoch"], history=history, args=vars(args)), {}
    for name, dl in [("val", val_dl), ("test", test_dl)]:
        probs, labels, videos, frames = predict(model, dl, device)
        result[name] = summarize(probs, labels)
        preds[name] = dict(video=videos, frame=frames, prob=np.round(probs, 4).tolist(), label=labels.tolist())
        print(f"== {name}: {json.dumps(result[name])}", flush=True)
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(args.out_dir, "preds.json"), "w") as f:
        json.dump(dict(classes=CLASSES, **preds), f)


if __name__ == "__main__":
    main()
