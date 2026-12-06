"""Quick test of the trained lung ultrasound models on the test videos of one CV fold.

Loads the segmentation checkpoint (LUS-022) and/or the classifier checkpoint (LUS-024) of fold k, runs them on the
test frames of splits/patient_v2_cv5_fold<k>.json and prints:
  - segmentation: pixel Dice per class (dataset-level, as in training);
  - presence per class ("is the class on the frame?"): segmentation = predicted mask > 0.1 % of the 384x384 crop,
    classifier = probability > 0.5; accuracy, sensitivity, specificity;
  - lung sliding in 4 categories (present / absent / lung point = both / none), confusion matrix.
Works on CUDA, Apple MPS or CPU (CPU/MPS: use --limit for a short check).

Run from the vjepa21/ folder:
    python -m vjepa_seg.evaluate_lus --data_root <revision_8> --csv <revision_8>/frames_label_v2.csv \
        --vjepa_repo third_party/vjepa2 --encoder_ckpt weights/vjepa2_1_vitb_dist_vitG_384.pt \
        --split_json splits/patient_v2_cv5_fold0.json \
        --seg_ckpt <synology>/weights/lus_segmentacia_LUS-022/fold0/best.pt \
        --cls_ckpt <synology>/weights/lus_klasifikacia_LUS-024/fold0/best.pt --limit 32
"""

import argparse
import contextlib
import json

import numpy as np
import torch

from .data import CLASSES, SegDataset, build_index, split_from_json
from .metrics import SegMeter
from .model import VJEPACls, VJEPASeg, load_vjepa21

SLIDING = ("present", "absent", "lung point", "none")
I_PRES, I_ABS = CLASSES.index("lungslidingpresent"), CLASSES.index("lungslidingabsent")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True, help="unzipped revision_8 (video_frames/, video_masks/, video_masks_tracks/)")
    p.add_argument("--csv", required=True, help="frames_label_v2.csv (data v2, made by scripts/recover_cvat_tracks.py)")
    p.add_argument("--vjepa_repo", required=True, help="clone of github.com/facebookresearch/vjepa2")
    p.add_argument("--encoder_ckpt", required=True, help="vjepa2_1_vitb_dist_vitG_384.pt (official V-JEPA 2.1 ViT-B)")
    p.add_argument("--split_json", required=True, help="splits/patient_v2_cv5_fold<k>.json (same k as the checkpoints)")
    p.add_argument("--subset", default="test", choices=["train", "val", "test"])
    p.add_argument("--seg_ckpt", default="", help="segmentation best.pt (LUS-022)")
    p.add_argument("--cls_ckpt", default="", help="classifier best.pt (LUS-024)")
    p.add_argument("--limit", type=int, default=0, help="evaluate only N frames spread over the subset (0 = all)")
    p.add_argument("--area_thr", type=float, default=0.001, help="segmentation presence: mask area fraction (0.001 = 0.1 %%)")
    p.add_argument("--prob_thr", type=float, default=0.5, help="classifier presence: probability")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--out", default="", help="optional json with all results")
    return p.parse_args()


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def load_model(kind, ckpt_path, args, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    encoder = load_vjepa21(args.vjepa_repo, args.encoder_ckpt, a.get("encoder", "vitb"))
    if kind == "seg":
        model = VJEPASeg(encoder, len(CLASSES), a["decoder"], None, 0, a.get("lora_rank", 0), a.get("lora_alpha") or None)
    else:
        model = VJEPACls(encoder, len(CLASSES), a.get("lora_rank", 0))
    model.head.load_state_dict(ck["head"])
    if ck.get("encoder") is not None:
        model.encoder.load_state_dict(ck["encoder"])
    print(f"{kind}: {ckpt_path} (epoch {ck.get('epoch')}, clip {a['clip_len']}, LoRA rank {a.get('lora_rank', 0)})", flush=True)
    return model.to(device).eval(), a


def sliding_category(present, absent):
    return np.where(present & absent, 2, np.where(present, 0, np.where(absent, 1, 3)))


def presence_report(name, pred, gt):
    """pred, gt: bool (N, C). Prints accuracy / sensitivity / specificity per class and the 4-way sliding matrix."""
    out = dict(per_class={})
    print(f"\n== {name}: presence per class (N = {len(gt)} frames)")
    print(f"  {'class':20s} {'GT+':>5s} {'TP':>5s} {'FN':>5s} {'FP':>5s} {'TN':>5s}  acc    sens   spec")
    for c, cname in enumerate(CLASSES):
        p, g = pred[:, c], gt[:, c]
        tp, fn, fp, tn = int((p & g).sum()), int((~p & g).sum()), int((p & ~g).sum()), int((~p & ~g).sum())
        acc = (tp + tn) / len(g)
        sens = tp / (tp + fn) if tp + fn else float("nan")
        spec = tn / (tn + fp) if tn + fp else float("nan")
        out["per_class"][cname] = dict(tp=tp, fn=fn, fp=fp, tn=tn, accuracy=acc, sensitivity=sens, specificity=spec)
        print(f"  {cname:20s} {tp + fn:5d} {tp:5d} {fn:5d} {fp:5d} {tn:5d}  {acc:.3f}  {sens:.3f}  {spec:.3f}")
    g4 = sliding_category(gt[:, I_PRES], gt[:, I_ABS])
    p4 = sliding_category(pred[:, I_PRES], pred[:, I_ABS])
    cm = np.zeros((4, 4), dtype=int)
    np.add.at(cm, (g4, p4), 1)
    out["sliding_confusion"] = cm.tolist()
    out["sliding_accuracy"] = float(np.trace(cm) / cm.sum())
    print(f"\n== {name}: lung sliding (rows = annotation, cols = prediction), accuracy {out['sliding_accuracy']:.3f}")
    print("  " + " " * 12 + "".join(f"{s:>12s}" for s in SLIDING))
    for i, s in enumerate(SLIDING):
        print(f"  {s:12s}" + "".join(f"{v:12d}" for v in cm[i]))
    return out


@torch.no_grad()
def main():
    args = parse_args()
    assert args.seg_ckpt or args.cls_ckpt, "give --seg_ckpt and/or --cls_ckpt"
    device = pick_device(args.device)
    print(f"device: {device}", flush=True)

    samples, n_skipped = build_index(args.data_root, args.csv)
    ss = split_from_json(samples, args.split_json)[args.subset]
    if args.limit:
        ss = ss[::max(1, len(ss) // args.limit)][:args.limit]
    print(f"{args.subset}: {len(ss)} frames from {len({s['video'] for s in ss})} videos "
          f"({n_skipped} CSV rows skipped: files missing)", flush=True)

    models = {}
    if args.seg_ckpt:
        models["seg"] = load_model("seg", args.seg_ckpt, args, device)
    if args.cls_ckpt:
        models["cls"] = load_model("cls", args.cls_ckpt, args, device)
    clip_len = next(iter(models.values()))[1]["clip_len"]
    img_size = next(iter(models.values()))[1]["img_size"]
    dl = torch.utils.data.DataLoader(SegDataset(ss, clip_len=clip_len, img_size=img_size),
                                     batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)

    meter = SegMeter(CLASSES)
    gt_all, seg_all, cls_all = [], [], []
    for i, (video, mask, target_t, _) in enumerate(dl):
        video, gt = video.to(device), mask.to(device) > 0.5
        gt_all.append(gt.flatten(2).any(-1).cpu().numpy())
        if "seg" in models:
            with autocast(device):
                prob = models["seg"][0](video, int(target_t[0])).float().sigmoid()
            pred = prob > 0.5
            meter.update(pred.cpu(), gt.cpu())  # float64 sums (not supported on MPS)
            seg_all.append((pred.flatten(2).float().mean(-1) > args.area_thr).cpu().numpy())
        if "cls" in models:
            with autocast(device):
                prob = models["cls"][0](video).float().sigmoid()
            cls_all.append((prob > args.prob_thr).cpu().numpy())
        print(f"  batch {i + 1}/{len(dl)}", end="\r", flush=True)
    gt_all = np.concatenate(gt_all)

    result = dict(subset=args.subset, n_frames=len(ss), split_json=args.split_json)
    if seg_all:
        res = meter.summary()
        print("\n== segmentation: pixel Dice per class (dataset-level)")
        for cname, v in res["per_class"].items():
            d = v["dice_global"] if v["n_gt_frames"] else None  # no GT frames: Dice undefined, not in macro
            print(f"  {cname:20s} GT frames {v['n_gt_frames']:5d}  Dice {'-' if d is None else f'{d:.3f}'}")
        print(f"  macro Dice {res['macro']['dice_global']:.3f}")
        result["segmentation"] = dict(dice=res, presence=presence_report("segmentation (mask > 0.1 %)", np.concatenate(seg_all), gt_all))
    if cls_all:
        result["classifier"] = dict(presence=presence_report("classifier (probability > 0.5)", np.concatenate(cls_all), gt_all))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)
        print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
