import torch
import torch.nn as nn

from contextlib import nullcontext
from tqdm import tqdm
from typing import List, Optional

from src.video_seg.metrics import IOUEval
from monai.losses import DiceLoss
from src.video_seg.utils import DiceBCELoss


def _run_one_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    criterion: nn.Module,
    num_classes: int,
    is_train: bool,
    optimizer: Optional[torch.optim.Optimizer] = None
    ):
    """
    Runs one epoch of training or validation.

    :param model: The neural network model.
    :param dataloader: The DataLoader for the current epoch.
    :param device: The computation device.
    :param criterion: The loss function.
    :param num_classes: Number of classes for segmentation.
    :param is_train: Boolean, True if it's a training epoch, False for validation.
    :param optimizer: The optimizer for training. Required if is_train is True.
    """
    model.train() if is_train else model.eval()

    running_loss = 0.0
    iou_eval = IOUEval(num_classes) if not is_train else None # IoU only for validation
    prog_bar = tqdm(
        dataloader,
        total=len(dataloader),
        bar_format='{l_bar}{bar:20}{r_bar}{bar:-20b}'
    )

    context = nullcontext() if is_train else torch.no_grad()

    with context:
        for i, data in enumerate(prog_bar):
            pixel_values, target = data[0].to(device), data[1].to(device)

            if is_train:
                assert optimizer is not None, "Optimizer must be provided for training"
                optimizer.zero_grad()
            outputs = model(pixel_values) # (B, 2, 64, H, W)
            
            if hasattr(criterion, "forward") and criterion.__class__.__name__ == "DiceBCELoss":
                target_corrected = target.permute(0, 3, 1, 2)          # [B,H,W,T] -> [B,T,H,W]
                target_for_loss = target_corrected.float()             # binary target for BCE/Dice

                if len(data) > 2:
                    weight_map = data[2].to(device).permute(0, 3, 1, 2).float()
                else:
                    weight_map = None

                loss = criterion(outputs, target_for_loss, weight_map)

                if not is_train:
                    preds = torch.argmax(outputs, dim=1)
                    iou_eval.addBatch(preds.data, target_corrected.data)

            elif isinstance(criterion, DiceLoss):
                target_corrected = target.permute(0, 3, 1, 2) # [B, H, W, D] -> [B, D, H, W]
                target_for_loss = target_corrected.unsqueeze(1).float() # [B, D, H, W] -> [B, 1, D, H, W]
                loss = criterion(outputs, target_for_loss)
                if not is_train:
                    iou_eval.addBatch(outputs.max(1)[1].data, target_for_loss.data)

            else : # CrossEntropyLoss
                
                upsampled_logits = nn.functional.interpolate(
                    outputs, size=target.shape[-3:],
                    mode="trilinear", # bilinear -> 4D trilinear-> 5D
                    align_corners=False
                )# ([B, 2, D, H, W]) -> ([B, 2, H, W, D])
                
                loss = criterion(upsampled_logits, target)
                # IoU only on validation
                if not is_train:
                    iou_eval.addBatch(upsampled_logits.max(1)[1].data, target.data)

            running_loss += loss.item()
            
            if is_train:
                loss.backward()
                optimizer.step()
# ## ----------------------------
#     if not is_train:
#         model.eval()

#         all_unique = {}
#         total_voxels = 0

#         with torch.no_grad():
#             prog_bar = tqdm(
#                 dataloader,
#                 total=len(dataloader),
#                 bar_format='{l_bar}{bar:20}{r_bar}{bar:-20b}'
#             )

#             for i, data in enumerate(prog_bar):

#                 pixel_values, target = data[0].to(device), data[1].to(device)

#                 logits = model(pixel_values)
#                 preds = torch.argmax(logits, dim=1)

#                 unique, counts = torch.unique(preds, return_counts=True)

#                 for u, c in zip(unique.cpu(), counts.cpu()):
#                     u = int(u.item())
#                     c = int(c.item())

#                     all_unique[u] = all_unique.get(u, 0) + c
#                     total_voxels += c

#         # final distribution of predicted classes across the entire validation set
#         print("\n[DEBUG GLOBAL PREDICTION DISTRIBUTION]")
#         for k, v in all_unique.items():
#             print(f"class {k} -> {v} voxels ({v/total_voxels:.4%})")
# # ------------------------------
                    

    epoch_loss = running_loss / len(dataloader)

    if not is_train:
        overall_acc, _, _, mIOU = iou_eval.getMetric()
        return epoch_loss, overall_acc, mIOU
    if is_train:
        return epoch_loss

def train(
    model: nn.Module,
    train_dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    classes_to_train: List[str]
):
    print('Training')
    return _run_one_epoch(
        model=model,
        dataloader=train_dataloader,
        device=device,
        criterion=criterion,
        num_classes=len(classes_to_train),
        is_train=True,
        optimizer=optimizer
    )

def validate(
    model: nn.Module,
    valid_dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    criterion: nn.Module,
    classes_to_train: List[str]
):
    print('Validating')
    return _run_one_epoch(
        model=model,
        dataloader=valid_dataloader,
        device=device,
        criterion=criterion,
        num_classes=len(classes_to_train),
        is_train=False
    )