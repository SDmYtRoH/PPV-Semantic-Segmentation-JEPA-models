"""Segmentation metrics for multi-label masks (one binary channel per class)."""

import torch


class SegMeter:
    """Accumulates, per class:
    - global (dataset-level) pixel TP/FP/FN -> Dice, IoU, precision, recall;
    - per-frame Dice/IoU averaged over frames where the class is present in GT;
    - frame-level presence detection (does the predicted mask contain >= min_area pixels?).
    All reductions run on the device of the inputs; only (C,)-sized sums are moved to CPU.
    """

    def __init__(self, classes, min_area=1):
        self.classes = classes
        self.min_area = min_area
        C = len(classes)
        self.tp = torch.zeros(C, dtype=torch.float64)
        self.fp = torch.zeros(C, dtype=torch.float64)
        self.fn = torch.zeros(C, dtype=torch.float64)
        self.dice_sum = torch.zeros(C, dtype=torch.float64)
        self.iou_sum = torch.zeros(C, dtype=torch.float64)
        self.n_gt = torch.zeros(C, dtype=torch.long)
        self.pres = torch.zeros(C, 4, dtype=torch.long)  # tp, fp, fn, tn of class presence

    @torch.no_grad()
    def update(self, pred, gt):
        """pred, gt: bool tensors (B, C, H, W)."""
        pred, gt = pred.bool().flatten(2), gt.bool().flatten(2)
        tp = (pred & gt).sum(-1).double()  # (B, C)
        fp = (pred & ~gt).sum(-1).double()
        fn = (~pred & gt).sum(-1).double()
        g = gt.any(-1)
        p = pred.sum(-1) >= self.min_area
        dice = torch.where(g, 2 * tp / (2 * tp + fp + fn).clamp_min(1), torch.zeros_like(tp))
        iou = torch.where(g, tp / (tp + fp + fn).clamp_min(1), torch.zeros_like(tp))
        self.tp += tp.sum(0).cpu()
        self.fp += fp.sum(0).cpu()
        self.fn += fn.sum(0).cpu()
        self.dice_sum += dice.sum(0).cpu()
        self.iou_sum += iou.sum(0).cpu()
        self.n_gt += g.sum(0).cpu()
        self.pres += torch.stack([(g & p).sum(0), (~g & p).sum(0), (g & ~p).sum(0), (~g & ~p).sum(0)], 1).cpu()

    def summary(self):
        per_class = {}
        for c, name in enumerate(self.classes):
            n_gt = int(self.n_gt[c])
            tp, fp, fn = self.tp[c].item(), self.fp[c].item(), self.fn[c].item()
            ptp, pfp, pfn, ptn = self.pres[c].tolist()
            per_class[name] = dict(
                n_gt_frames=n_gt,
                dice_global=2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) > 0 else None,
                iou_global=tp / (tp + fp + fn) if (tp + fp + fn) > 0 else None,
                pixel_precision=tp / (tp + fp) if (tp + fp) > 0 else None,
                pixel_recall=tp / (tp + fn) if (tp + fn) > 0 else None,
                dice_per_frame=self.dice_sum[c].item() / n_gt if n_gt else None,
                iou_per_frame=self.iou_sum[c].item() / n_gt if n_gt else None,
                presence_precision=ptp / (ptp + pfp) if (ptp + pfp) > 0 else None,
                presence_recall=ptp / (ptp + pfn) if (ptp + pfn) > 0 else None,
                false_positive_frames=pfp,
            )
        evaluated = [v for v in per_class.values() if v["n_gt_frames"] > 0]
        macro = {
            k: sum(v[k] for v in evaluated) / len(evaluated) if evaluated else None
            for k in ("dice_global", "iou_global", "dice_per_frame", "iou_per_frame")
        }
        return dict(macro=macro, per_class=per_class, n_classes_evaluated=len(evaluated))
