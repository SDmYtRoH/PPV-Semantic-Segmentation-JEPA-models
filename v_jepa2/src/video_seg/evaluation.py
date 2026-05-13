# src/video_seg/evaluation.py

import torch
import torch.nn as nn
from tqdm import tqdm

from src.video_seg.utils import frame_level_confusion_matrix, pixel_confusion_matrix, load_model_for_inference

def evaluate_on_test_set(model, test_dataloader, device, best_model_path, threshold=2):
    """ Evaluate the trained model on the test set and compute confusion matrices at both pixel and frame levels."""
    model = load_model_for_inference(best_model_path, model, device=device)

    pixel_total_TP, pixel_total_TN, pixel_total_FP, pixel_total_FN = 0, 0, 0, 0
    frame_total_TP, frame_total_TN, frame_total_FP, frame_total_FN = 0, 0, 0, 0

    test_prog_bar = tqdm(
        test_dataloader,
        total=len(test_dataloader),
        desc="Testing",
        bar_format='{l_bar}{bar:20}{r_bar}{bar:-20b}'
    )

    with torch.no_grad():
        for data in test_prog_bar:
            images, targets = data[0].to(device), data[1].to(device)

            outputs = model(images)

            if outputs.shape[-3:] != targets.shape[-3:]:
                outputs = nn.functional.interpolate(
                    outputs, size=targets.shape[-3:],
                    mode="trilinear",
                    align_corners=False
                )

            preds = torch.argmax(outputs, dim=1)

            pixel_tp, pixel_tn, pixel_fp, pixel_fn = pixel_confusion_matrix(preds, targets)
            pixel_total_TP += pixel_tp
            pixel_total_TN += pixel_tn
            pixel_total_FP += pixel_fp
            pixel_total_FN += pixel_fn

            frame_TP, frame_TN, frame_FP, frame_FN = frame_level_confusion_matrix(
                preds, targets, threshold_pixels=threshold
            )
            frame_total_TP += frame_TP
            frame_total_TN += frame_TN
            frame_total_FP += frame_FP
            frame_total_FN += frame_FN

    return {
        "pixel": (pixel_total_TP, pixel_total_TN, pixel_total_FP, pixel_total_FN),
        "frame": (frame_total_TP, frame_total_TN, frame_total_FP, frame_total_FN),
    }

def compute_metrics(tp, tn, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    dice = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "dice": dice,
    }

def print_metrics(title, tp, tn, fp, fn):
    metrics = compute_metrics(tp, tn, fp, fn)
    print(f"\n{title}")
    print(f"TP: {tp}")
    print(f"TN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")