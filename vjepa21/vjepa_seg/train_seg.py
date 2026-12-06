"""V-JEPA 2.1 ViT-B/16 + segmentation decoder on APVV_Lung masks.

Encoder frozen (default) or last K blocks fine-tuned; decoder = linear probe or light DPT.
Run from the code root:  python -m vjepa_seg.train_seg --data_root ... --csv ... --out_dir ...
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

from .data import CLASSES, SegDataset, build_index, logits_to_full_res, split_from_json, split_samples
from .metrics import SegMeter
from .model import VJEPASeg, load_vjepa21


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True, help="folder with video_frames/ and video_masks/")
    p.add_argument("--csv", required=True, help="path to frames_label_full_final_all.csv")
    p.add_argument("--split_json", default="", help="fold_*.json with {name, subset} per video; empty = random video split")
    p.add_argument("--vjepa_repo", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--encoder", choices=["vitb", "vitl"], default="vitb", help="V-JEPA 2.1 encoder size (must match --ckpt)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--decoder", choices=["linear", "dpt"], default="linear")
    p.add_argument("--clip_len", type=int, default=16, help="1 = image mode, even number >= 2 = video mode")
    p.add_argument("--frame_step", type=int, default=1)
    p.add_argument("--img_size", type=int, default=384)
    p.add_argument("--crop", choices=["usg", "none"], default="usg")
    p.add_argument("--feat_layers", default="last", help="linear decoder: 'last' or comma list from 2,5,8,11")
    p.add_argument("--unfreeze_last_blocks", type=int, default=0, help="0 = frozen encoder")
    p.add_argument("--lora_rank", type=int, default=0, help="LoRA on qkv/proj of all encoder blocks (0 = off); lr = --backbone_lr")
    p.add_argument("--lora_alpha", type=float, default=0, help="LoRA scale alpha (0 = equal to rank)")
    p.add_argument("--init_from", default="", help="stage 1 checkpoint (best.pt): start from its trained decoder")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--max_steps", type=int, default=0, help="stop after this many steps (0 = no limit)")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3, help="decoder lr")
    p.add_argument("--backbone_lr", type=float, default=1e-5)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--dice_weight", type=float, default=1.0)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_preds", type=int, default=8, help="number of val/test frames to save as full-res masks")
    p.add_argument("--extra_targets", type=int, default=0,
                   help="training: also supervise up to N other annotated frames inside the clip (0 = centre frame only)")
    p.add_argument("--aug", action="store_true", help="ultrasound-safe crop/intensity augmentation (training only)")
    p.add_argument("--smoke", action="store_true", help="extra shape/memory checks")
    return p.parse_args()


def dice_loss(logits, target, eps=1.0):
    """Soft Dice over the batch, only for classes present in the batch GT."""
    prob = logits.sigmoid()
    inter = (prob * target).sum((0, 2, 3))
    denom = prob.sum((0, 2, 3)) + target.sum((0, 2, 3))
    present = target.sum((0, 2, 3)) > 0
    if not present.any():
        return logits.sum() * 0
    dice = (2 * inter + eps) / (denom + eps)
    return (1 - dice[present]).mean()


def smoke_checks(model, device, img_size, clip_len):
    print("== smoke: forward on random input", flush=True)
    model.eval()
    for T in sorted({1, 2, clip_len}):
        x = torch.randn(2, 3, T, img_size, img_size, device=device)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            toks = model.tokens(x)
            logits = model(x, T // 2)
        torch.cuda.synchronize()
        print(f"  T={T:3d} tokens={[tuple(t.shape) for t in toks]} logits={tuple(logits.shape)} "
              f"time={time.time() - t0:.2f}s peak_mem={torch.cuda.max_memory_allocated() / 2**30:.2f}GB", flush=True)


@torch.no_grad()
def evaluate(model, loader, device, threshold, save_dir=None, save_n=0):
    model.eval()
    meter = SegMeter(CLASSES)
    saved = 0
    for video, mask, target_t, meta in loader:
        video, mask = video.to(device, non_blocking=True), mask.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(video, int(target_t[0]))
        meter.update(logits.float().sigmoid() > threshold, mask > 0.5)
        for b in range(video.shape[0]):
            if saved >= save_n:
                break
            save_full_res_masks(logits[b], meta, b, threshold, save_dir)
            saved += 1
    return meter.summary()


def save_full_res_masks(logits, meta, b, threshold, save_dir):
    """Predicted masks in original frame coordinates, one binary PNG per class
    (same naming idea as GT: frame_<N>_<class>_pred.png)."""
    full = logits_to_full_res(logits, meta["box"][b], meta["orig_size"][b]).sigmoid() > threshold
    out = os.path.join(save_dir, meta["video"][b])
    os.makedirs(out, exist_ok=True)
    frame = int(meta["frame"][b])
    for c, name in enumerate(CLASSES):
        if full[c].any():
            Image.fromarray(full[c].cpu().numpy().astype(np.uint8) * 255).save(
                os.path.join(out, f"frame_{frame}_{name}_pred.png"))


def save_checkpoint(path, model, args, epoch, val_macro):
    """Decoder always; encoder only when part of it is trained (frozen = original V-JEPA weights)."""
    torch.save(dict(
        head=model.head.state_dict(),
        encoder=model.encoder.state_dict() if model.encoder_trainable else None,
        args=vars(args), classes=CLASSES, epoch=epoch, val_macro=val_macro,
    ), path)


def print_per_class(title, res):
    print(f"== {title} macro: {json.dumps(res['macro'])}", flush=True)
    for name, v in res["per_class"].items():
        if v["n_gt_frames"] or v["false_positive_frames"]:
            f = lambda x: "-" if x is None else f"{x:.3f}"
            print(f"  {name:20s} n_gt={v['n_gt_frames']:5d} dice_global={f(v['dice_global'])} "
                  f"dice_per_frame={f(v['dice_per_frame'])} pres_P={f(v['presence_precision'])} "
                  f"pres_R={f(v['presence_recall'])} fp_frames={v['false_positive_frames']}", flush=True)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    assert args.clip_len == 1 or args.clip_len % 2 == 0, "clip_len must be 1 or even (tubelet size 2)"
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda")
    print(f"device: {torch.cuda.get_device_name(0)}  torch {torch.__version__}", flush=True)

    samples, n_skipped = build_index(args.data_root, args.csv)
    if args.split_json:
        splits, split_mode = split_from_json(samples, args.split_json, args.val_frac, args.seed), "json"
    else:
        train_s, val_s, split_mode = split_samples(samples, args.val_frac, args.seed)
        splits = dict(train=train_s, val=val_s, test=[])
    print(f"index: {len(samples)} annotated frames, {len({s['video'] for s in samples})} videos, "
          f"{n_skipped} CSV rows skipped (files not on disk)", flush=True)
    for k, ss in splits.items():
        counts = {c: sum(any(m[0] == c for m in s["masks"]) for s in ss) for c in CLASSES}
        print(f"split[{split_mode}] {k}: {len(ss)} frames, {len({s['video'] for s in ss})} videos, per class {counts}", flush=True)
    if split_mode == "temporal":
        print("WARNING: temporal split inside videos leaks information; use only for smoke tests", flush=True)
    with open(os.path.join(args.out_dir, "split.json"), "w") as f:
        json.dump({k: sorted({s["video"] for s in ss}) for k, ss in splits.items()}, f, indent=1)

    ds_kw = dict(clip_len=args.clip_len, frame_step=args.frame_step, img_size=args.img_size, crop=args.crop)
    dl_kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True,
                 persistent_workers=args.num_workers > 0)
    train_ds = SegDataset(splits["train"], hflip=True, extra_targets=args.extra_targets, aug=args.aug, **ds_kw)
    train_dl = torch.utils.data.DataLoader(train_ds, shuffle=True,
                                           drop_last=len(splits["train"]) > args.batch_size, **dl_kw)
    val_dl = torch.utils.data.DataLoader(SegDataset(splits["val"], **ds_kw), shuffle=False, **dl_kw)
    test_dl = (torch.utils.data.DataLoader(SegDataset(splits["test"], **ds_kw), shuffle=False, **dl_kw)
               if splits["test"] else None)

    t0 = time.time()
    encoder = load_vjepa21(args.vjepa_repo, args.ckpt, args.encoder)
    print(f"encoder loaded (strict) in {time.time() - t0:.1f}s, "
          f"{sum(p.numel() for p in encoder.parameters()) / 1e6:.1f}M params", flush=True)
    feat_layers = None if args.feat_layers == "last" else [int(x) for x in args.feat_layers.split(",")]
    model = VJEPASeg(encoder, len(CLASSES), args.decoder, feat_layers, args.unfreeze_last_blocks,
                     args.lora_rank, args.lora_alpha or None).to(device)
    if args.init_from:
        # stage 2 (LP-FT): the decoder is already trained on the frozen encoder, so the first
        # gradients reaching the unfrozen blocks are meaningful instead of random-head noise
        init = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.head.load_state_dict(init["head"], strict=True)
        print(f"decoder initialised from {args.init_from} (stage 1 epoch {init.get('epoch')}, "
              f"val {init.get('val_macro')})", flush=True)

    if args.smoke:
        smoke_checks(model, device, args.img_size, args.clip_len)

    head_params = list(model.head.parameters())
    groups = [dict(params=head_params, lr=args.lr)]
    backbone_params = [p for p in model.encoder.parameters() if p.requires_grad]
    if backbone_params:
        groups.append(dict(params=backbone_params, lr=args.backbone_lr))
    print(f"trainable params: decoder {sum(p.numel() for p in head_params) / 1e6:.3f}M, "
          f"encoder {sum(p.numel() for p in backbone_params) / 1e6:.3f}M", flush=True)
    opt = torch.optim.AdamW(groups, weight_decay=args.wd)
    total_steps = args.epochs * len(train_dl)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=total_steps, pct_start=0.1)

    best, history, step = -1.0, [], 0
    best_path, last_path = os.path.join(args.out_dir, "best.pt"), os.path.join(args.out_dir, "last.pt")
    for epoch in range(args.epochs):
        model.train()
        t_ep, losses = time.time(), []
        for video, mask, target_t, _ in train_dl:
            video, mask = video.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if args.extra_targets:
                    ts = target_t.to(device)
                    logits = model.forward_multi(video, ts)
                    mask = mask[ts >= 0]
                else:
                    logits = model(video, int(target_t[0]))
            logits = logits.float()
            loss = F.binary_cross_entropy_with_logits(logits, mask) + args.dice_weight * dice_loss(logits, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
            step += 1
            if step >= total_steps:
                break
        t_train = time.time() - t_ep
        res = evaluate(model, val_dl, device, args.threshold)
        rec = dict(epoch=epoch, step=step, train_loss=float(np.mean(losses)), train_time_s=round(t_train, 1),
                   epoch_time_s=round(time.time() - t_ep, 1), peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                   val=res["macro"], val_dice_per_class={k: v["dice_global"] for k, v in res["per_class"].items()})
        history.append(rec)
        print(json.dumps(rec), flush=True)
        save_checkpoint(last_path, model, args, epoch, res["macro"])
        score = res["macro"]["dice_global"] or 0.0
        if score > best:
            best = score
            save_checkpoint(best_path, model, args, epoch, res["macro"])
        if step >= total_steps:
            break

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.head.load_state_dict(ckpt["head"])
    if ckpt["encoder"] is not None:
        model.encoder.load_state_dict(ckpt["encoder"])
    result = dict(split=split_mode, n_frames={k: len(v) for k, v in splits.items()}, best_epoch=ckpt["epoch"],
                  history=history, args=vars(args))
    result["val"] = evaluate(model, val_dl, device, args.threshold, os.path.join(args.out_dir, "pred_masks_val"), args.save_preds)
    print_per_class(f"val (best epoch {ckpt['epoch']})", result["val"])
    if test_dl is not None:
        result["test"] = evaluate(model, test_dl, device, args.threshold, os.path.join(args.out_dir, "pred_masks_test"), args.save_preds)
        print_per_class("test", result["test"])
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
