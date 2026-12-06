import torch
import os
import torch.nn as nn

class SaveBestModel:
    """
    Class to save the best model while training. If the current epoch's 
    validation loss is less than the previous least less, then save the
    model state.
    """
    def __init__(self, best_valid_loss=float('inf')):
        self.best_valid_loss = best_valid_loss
        
    def __call__(
        self, current_valid_loss, epoch, model, out_dir, optimizer, criterion, name='model'
    ):
        if current_valid_loss < self.best_valid_loss:
            self.best_valid_loss = current_valid_loss
            # print(f"\nBest validation loss: {self.best_valid_loss}")
            print(f"\nSaving best model for epoch: {epoch+1}\n")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': criterion,
                }, os.path.join(out_dir, 'best_'+name+'.pth'))


def save_model(epochs, model, optimizer, criterion, out_dir, name='model'):
    """
    Function to save the trained model to disk.
    """
    torch.save({
                'epochs': epochs,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': criterion,
                }, os.path.join(out_dir, name+'.pth'))


def load_model_for_inference(filepath, model, device='cpu'):
    """
    Load model for inference.
    """
    checkpoint = torch.load(filepath, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    return model


def frame_level_confusion_matrix(preds, targets, threshold_pixels=10):
    """
    preds: tenzor predictions [Batch, H, W] (or [Batch, Frames, H, W])
    targets: tenzor real masks [Batch, H, W] 
    Calculate TP, TN, FP, FN on the level of individual frames.
    """
    # Якщо дані 3D [Batch, H, W] (наш chunk_size=64 - це скоріше батч кадрів)
    if preds.ndim == 3:
        preds_tumor_pixels_per_frame = preds.sum(dim=(1, 2))
        targets_tumor_pixels_per_frame = targets.sum(dim=(1, 2))
    # Якщо дані 4D [Batch, Frames, H, W]
    elif preds.ndim == 4:
        preds_tumor_pixels_per_frame = preds.sum(dim=(2, 3))
        targets_tumor_pixels_per_frame = targets.sum(dim=(2, 3))
    
    # Визначаємо, чи є пухлина на кадрі
    preds_has_tumor = (preds_tumor_pixels_per_frame >= threshold_pixels)
    targets_has_tumor = (targets_tumor_pixels_per_frame >= threshold_pixels)
    
    TP = (preds_has_tumor & targets_has_tumor).sum().item()
    TN = (~preds_has_tumor & ~targets_has_tumor).sum().item()
    FP = (preds_has_tumor & ~targets_has_tumor).sum().item()
    FN = (~preds_has_tumor & targets_has_tumor).sum().item()
    
    return TP, TN, FP, FN

def pixel_confusion_matrix(preds, targets):
    """
    preds:   tensor [B,H,W] or [B,T,H,W], binery predictions (0/1)
    targets: tensor of the same shape, binary ground truth (0/1)
    """

    preds = preds.bool()
    targets = targets.bool()

    TP = (preds & targets).sum().item()
    TN = ((~preds) & (~targets)).sum().item()
    FP = (preds & (~targets)).sum().item()
    FN = ((~preds) & targets).sum().item()

    return TP, TN, FP, FN


class DiceBCELoss(nn.Module):
    def __init__(self, dice_weight=0.7, bce_weight=0.3, eps=1e-6):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.eps = eps
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits, target, weight_map=None):
        # logits: [B, 2, T, H, W]
        tumor_logits = logits[:, 1]          # [B, T, H, W]
        target = target.float()              # [B, T, H, W]

        if weight_map is None:
            weight_map = torch.ones_like(target)

        probs = torch.sigmoid(tumor_logits)

        intersection = (weight_map * probs * target).sum(dim=(1, 2, 3))
        denom = (weight_map * (probs + target)).sum(dim=(1, 2, 3))
        dice_loss = 1.0 - ((2.0 * intersection + self.eps) / (denom + self.eps)).mean()

        bce_loss = (self.bce(tumor_logits, target) * weight_map).mean()

        return self.dice_weight * dice_loss + self.bce_weight * bce_loss