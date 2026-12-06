"""Brain tumour segmentation on BraTS FLAIR with the best lung-ultrasound setup (LUS-022):
V-JEPA 2.1 ViT-B/16 384 frozen + LoRA rank 8, DPT-lite decoder, clip of 32 axial slices -> mask of the centre slice.

Outputs: 4 sigmoid channels WT / TC / ET / RC (brats_seg/data.py). Metrics: per-case 3D Dice (BraTS convention:
empty GT and empty prediction = 1) averaged over cases, and global Dice; ANY = WT or RC vs label > 0 (the binary
target of the earlier I-JEPA / V-JEPA 2 runs). Model selection: mean per-case Dice of WT, TC, ET on val
(every --val_stride-th slice). Test uses every slice.
Run from the code root:  python -m brats_seg.train --root ... --split_json ... --out_dir ...
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from vjepa_seg.model import VJEPASeg, load_vjepa21
from vjepa_seg.train_seg import dice_loss

from .data import REGIONS, BratsClips, eval_items, load_split, logits_to_orig, regions, train_items


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="output of brats_seg/prepare.py (img/, seg/, cases.json)")
    p.add_argument("--split_json", required=True)
    p.add_argument("--vjepa_repo", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--clip_len", type=int, default=32)
    p.add_argument("--img_size", type=int, default=384)
    p.add_argument("--per_case", type=int, default=8, help="training slices per case and epoch (half in the tumour)")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--backbone_lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--aug", action="store_true")
    p.add_argument("--val_stride", type=int, default=8)
    p.add_argument("--test_stride", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="4 cases per split, 1 epoch")
    return p.parse_args()


class CaseMeter:
    """Per case and region: TP / FP / FN voxels over the evaluated slices."""

    names = REGIONS + ["ANY"]

    def __init__(self):
        self.c = {}

    def update(self, case, pred, gt):
        """pred, gt: bool numpy (R+1, H, W)."""
        tp = (pred & gt).reshape(len(self.names), -1).sum(1)
        fp = (pred & ~gt).reshape(len(self.names), -1).sum(1)
        fn = (~pred & gt).reshape(len(self.names), -1).sum(1)
        acc = self.c.setdefault(case, np.zeros((3, len(self.names)), np.int64))
        acc += np.stack([tp, fp, fn])

    def summary(self):
        a = np.stack(list(self.c.values()))  # (cases, 3, R+1)
        tp, fp, fn = a[:, 0], a[:, 1], a[:, 2]
        denom = 2 * tp + fp + fn
        case_dice = np.where(denom == 0, 1.0, 2 * tp / np.maximum(denom, 1))
        g = a.sum(0)
        res = dict(n_cases=len(self.c))
        for k, n in enumerate(self.names):
            res[n] = dict(dice_case_mean=round(float(case_dice[:, k].mean()), 4),
                          dice_global=round(float(2 * g[0, k] / max(2 * g[0, k] + g[1, k] + g[2, k], 1)), 4),
                          cases_with_gt=int((tp[:, k] + fn[:, k] > 0).sum()))
        res["mean_WT_TC_ET"] = round(float(np.mean([res[n]["dice_case_mean"] for n in ("WT", "TC", "ET")])), 4)
        res["per_case"] = {c: [round(float(x), 4) for x in case_dice[i]] for i, c in enumerate(self.c)}
        return res


@torch.no_grad()
def evaluate(model, ds, args, device, save_dir=None):
    model.eval()
    meter = CaseMeter()
    dl = torch.utils.data.DataLoader(ds, batch_size=2 * args.batch_size, num_workers=args.num_workers, shuffle=False)
    preds = {}
    for video, _, t0, meta in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(video.to(device, non_blocking=True), int(t0[0]))
        for b in range(video.shape[0]):
            case, z = meta["case"][b], int(meta["z"][b])
            pred = (logits_to_orig(logits[b], meta["pad"][b], meta["orig"][b]) > 0).cpu().numpy()
            seg = np.asarray(ds.arrays(case)[1][z])
            gt = regions(seg)
            pred = np.concatenate([pred, (pred[0] | pred[3])[None]])
            gt = np.concatenate([gt, (seg > 0)[None]])
            meter.update(case, pred, gt)
            if save_dir is not None:
                bits = np.zeros(pred.shape[1:], np.uint8)
                for r in range(len(REGIONS)):
                    bits |= pred[r].astype(np.uint8) << r
                preds.setdefault(case, {})[z] = bits
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        for case, slices in preds.items():
            Z, H, W = ds.arrays(case)[0].shape
            vol = np.zeros((Z, H, W), np.uint8)
            for z, bits in slices.items():
                vol[z] = bits
            np.savez_compressed(os.path.join(save_dir, f"{case}.npz"), pred_bits=vol, regions=np.array(REGIONS))
    return meter.summary()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda")
    with open(os.path.join(args.root, "cases.json")) as f:
        info = json.load(f)
    splits = {s: [c for c in load_split(args.split_json, s) if c in info and info[c]["brain_z"]]
              for s in ("train", "val", "test")}
    if args.smoke:
        splits = {k: v[:4] for k, v in splits.items()}
        args.epochs = 1
    for k, v in splits.items():
        print(f"{k}: {len(v)} cases", flush=True)

    encoder = load_vjepa21(args.vjepa_repo, args.ckpt, "vitb")
    model = VJEPASeg(encoder, len(REGIONS), "dpt", None, 0, args.lora_rank).to(device)
    groups = [dict(params=list(model.head.parameters()), lr=args.lr)]
    backbone = [p for p in model.encoder.parameters() if p.requires_grad]
    if backbone:
        groups.append(dict(params=backbone, lr=args.backbone_lr))
    opt = torch.optim.AdamW(groups, weight_decay=args.wd)
    steps_per_epoch = len(splits["train"]) * args.per_case // args.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups],
                                                total_steps=args.epochs * steps_per_epoch, pct_start=0.1)
    ds_kw = dict(clip_len=args.clip_len, img_size=args.img_size)
    val_ds = BratsClips(args.root, eval_items(splits["val"], info, args.val_stride), **ds_kw)
    print(f"train {steps_per_epoch} steps/epoch, val {len(val_ds)} slices", flush=True)

    rng = random.Random(args.seed)
    best, history, step = -1.0, [], 0
    best_path = os.path.join(args.out_dir, "best.pt")
    for epoch in range(args.epochs):
        model.train()
        t0, losses = time.time(), []
        train_ds = BratsClips(args.root, train_items(splits["train"], info, args.per_case, rng),
                              aug=args.aug, hflip=True, **ds_kw)
        dl = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                                         num_workers=args.num_workers, pin_memory=True)
        for video, mask, tt, _ in dl:
            video, mask = video.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(video, int(tt[0]))
            logits = logits.float()
            loss = F.binary_cross_entropy_with_logits(logits, mask) + dice_loss(logits, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step < args.epochs * steps_per_epoch - 1:
                sched.step()
            step += 1
            losses.append(loss.item())
        t_train = time.time() - t0
        res = evaluate(model, val_ds, args, device)
        res.pop("per_case")
        rec = dict(epoch=epoch, train_loss=float(np.mean(losses)), train_time_s=round(t_train, 1),
                   epoch_time_s=round(time.time() - t0, 1),
                   peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), val=res)
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if res["mean_WT_TC_ET"] > best:
            best = res["mean_WT_TC_ET"]
            torch.save(dict(head=model.head.state_dict(), encoder=model.encoder.state_dict() if backbone else None,
                            args=vars(args), regions=REGIONS, epoch=epoch), best_path)

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.head.load_state_dict(ckpt["head"])
    if ckpt["encoder"] is not None:
        model.encoder.load_state_dict(ckpt["encoder"])
    result = dict(best_epoch=ckpt["epoch"], history=history, args=vars(args), n_cases={k: len(v) for k, v in splits.items()})
    result["val"] = evaluate(model, BratsClips(args.root, eval_items(splits["val"], info, args.test_stride), **ds_kw),
                             args, device)
    print("== val", json.dumps({k: v for k, v in result["val"].items() if k != "per_case"}), flush=True)
    result["test"] = evaluate(model, BratsClips(args.root, eval_items(splits["test"], info, args.test_stride), **ds_kw),
                              args, device, save_dir=os.path.join(args.out_dir, "test_preds"))
    print("== test", json.dumps({k: v for k, v in result["test"].items() if k != "per_case"}), flush=True)
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
