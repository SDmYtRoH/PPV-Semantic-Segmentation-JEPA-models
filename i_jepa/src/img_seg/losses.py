import torch
import torch.nn as nn
import torch.nn.functional as F



class DiceBCELoss(nn.Module):
    def __init__(self, smooth: float = 1.0, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.smooth = smooth
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.dim() != 4:
            raise ValueError(f"Expected logits with shape [B, C, H, W], got {tuple(logits.shape)}")

        if logits.size(1) == 1:
            foreground_logits = logits[:, 0]
        else:
            foreground_logits = logits[:, 1]

        target = target.float()
        if target.dim() == 4 and target.size(1) == 1:
            target = target[:, 0]

        bce_loss = F.binary_cross_entropy_with_logits(foreground_logits, target)

        probabilities = torch.sigmoid(foreground_logits)

        # Sum over spatial dimensions (H, W) to get per-batch Dice scores
        intersection = torch.sum(probabilities * target, dim=(1, 2))
        denominator = torch.sum(probabilities, dim=(1, 2)) + torch.sum(target, dim=(1, 2))
        dice_score = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        dice_loss = 1.0 - dice_score.mean()

        return self.bce_weight * bce_loss + self.dice_weight * dice_loss