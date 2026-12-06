# src/img_seg/evaluation.py

import torch
import torch.nn as nn
from tqdm import tqdm


def load_model_for_inference(best_model_path, model, device):
    """Load the best model weights for inference."""
    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    return model


def pixel_confusion_matrix(predictions, targets):
    """
    Compute pixel-level confusion matrix for binary segmentation.
    
    :param predictions: Tensor of shape [B, H, W] with predicted class (0 or 1)
    :param targets: Tensor of shape [B, H, W] with ground truth class (0 or 1)
    :return: Tuple (TP, TN, FP, FN) - counts of each confusion matrix element
    """
    predictions = predictions.flatten()
    targets = targets.flatten()
    
    tp = torch.sum((predictions == 1) & (targets == 1)).item()
    tn = torch.sum((predictions == 0) & (targets == 0)).item()
    fp = torch.sum((predictions == 1) & (targets == 0)).item()
    fn = torch.sum((predictions == 0) & (targets == 1)).item()
    
    return tp, tn, fp, fn


def evaluate_on_test_set(model, test_dataloader, device, best_model_path):
    """
    Evaluate the trained model on the test set and compute confusion matrix at pixel level.
    
    :param model: The neural network model.
    :param test_dataloader: DataLoader for the test set.
    :param device: Device (cuda or cpu).
    :param best_model_path: Path to the best model checkpoint.
    :return: Dictionary with pixel-level TP, TN, FP, FN
    """
    model = load_model_for_inference(best_model_path, model, device=device)
    
    pixel_total_TP = 0
    pixel_total_TN = 0
    pixel_total_FP = 0
    pixel_total_FN = 0
    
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
            
            # Interpolate to match target size if needed
            if outputs.shape[-2:] != targets.shape[-2:]:
                outputs = nn.functional.interpolate(
                    outputs, size=targets.shape[-2:],
                    mode="bilinear",
                    align_corners=False
                )
            
            # Get predictions: argmax over channel dimension
            preds = torch.argmax(outputs, dim=1)  # [B, H, W]
            
            # Compute pixel-level confusion matrix
            tp, tn, fp, fn = pixel_confusion_matrix(preds, targets)
            pixel_total_TP += tp
            pixel_total_TN += tn
            pixel_total_FP += fp
            pixel_total_FN += fn
    
    return {
        "pixel": (pixel_total_TP, pixel_total_TN, pixel_total_FP, pixel_total_FN),
    }


def compute_metrics(tp, tn, fp, fn):
    """
    Compute binary classification metrics from confusion matrix.
    
    :param tp: True Positives
    :param tn: True Negatives
    :param fp: False Positives
    :param fn: False Negatives
    :return: Dictionary with precision, recall, F1, and Dice scores
    """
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
    """
    Print pixel-level metrics from confusion matrix.
    
    :param title: Title for the metrics section
    :param tp: True Positives
    :param tn: True Negatives
    :param fp: False Positives
    :param fn: False Negatives
    """
    metrics = compute_metrics(tp, tn, fp, fn)
    print(f"\n{'='*50}")
    print(f"{title}")
    print(f"{'='*50}")
    print(f"TP: {tp}")
    print(f"TN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"-{'-'*48}")
    for name, value in metrics.items():
        print(f"{name.upper():12s}: {value:.4f}")
    print(f"{'='*50}")
