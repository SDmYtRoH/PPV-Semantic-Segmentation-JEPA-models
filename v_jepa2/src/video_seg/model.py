import math
import torch
import torch.nn as nn
import numpy as np
import os
from transformers import AutoVideoProcessor, AutoModel
from src.video_seg.config import Config


class UNet3DDecoder(nn.Module):
    """3D U-Net-style decoder"""
    def __init__(self, in_channels: int = 1024, num_classes: int = 2):
        super().__init__()
        
        self.up1 = self._make_up_block(in_channels, 512, t_stride=2, s_stride=2)   # 32→64, 16→32
        self.up2 = self._make_up_block(512, 256,  t_stride=1, s_stride=2)          # 64→64, 32→64
        self.up3 = self._make_up_block(256, 128,  t_stride=1, s_stride=2)          # →128
        self.up4 = self._make_up_block(128, 64,   t_stride=1, s_stride=2)          # →256
        
        self.final_conv = nn.Conv3d(64, num_classes, kernel_size=1)

    def _make_up_block(self, in_c: int, out_c: int, t_stride: int, s_stride: int):
        return nn.Sequential(
            nn.ConvTranspose3d(in_c, out_c, kernel_size=(t_stride, s_stride, s_stride),
                               stride=(t_stride, s_stride, s_stride), padding=0),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)
        return self.final_conv(x)



# class UNet3DDecoder(nn.Module):
#     def __init__(self, in_channels: int = 1024, num_classes: int = 2):
#         super().__init__()

#         self.up1 = self._make_up_block(in_channels, 512, t_stride=2, s_stride=2)
#         self.up2 = self._make_up_block(512, 256, t_stride=1, s_stride=2)
#         self.up3 = self._make_up_block(256, 128, t_stride=1, s_stride=2)
#         self.up4 = self._make_up_block(128, 64, t_stride=1, s_stride=2)

#         self.skip1_proj = nn.Conv3d(512, 512, kernel_size=1)
#         self.skip2_proj = nn.Conv3d(256, 256, kernel_size=1)
#         self.skip3_proj = nn.Conv3d(128, 128, kernel_size=1)

#         self.fuse1 = nn.Conv3d(512 + 512, 512, kernel_size=3, padding=1)
#         self.fuse2 = nn.Conv3d(256 + 256, 256, kernel_size=3, padding=1)
#         self.fuse3 = nn.Conv3d(128 + 128, 128, kernel_size=3, padding=1)

#         self.final_conv = nn.Conv3d(64, num_classes, kernel_size=1)

#     def _make_up_block(self, in_c: int, out_c: int, t_stride: int, s_stride: int):
#         return nn.Sequential(
#             nn.ConvTranspose3d(
#                 in_c, out_c,
#                 kernel_size=(t_stride, s_stride, s_stride),
#                 stride=(t_stride, s_stride, s_stride),
#                 padding=0
#             ),
#             nn.BatchNorm3d(out_c),
#             nn.ReLU(inplace=True),
#             nn.Conv3d(out_c, out_c, kernel_size=3, padding=1),
#             nn.BatchNorm3d(out_c),
#             nn.ReLU(inplace=True),
#         )

#     def forward(self, x):
#         x1 = self.up1(x)
#         x2 = self.up2(x1)
#         x3 = self.up3(x2)
#         x4 = self.up4(x3)

#         x3_skip = self.skip3_proj(x3)
#         x3 = torch.cat([x3, x3_skip], dim=1)
#         x3 = self.fuse3(x3)

#         x2_skip = self.skip2_proj(x2)
#         x2 = torch.cat([x2, x2_skip], dim=1)
#         x2 = self.fuse2(x2)

#         x1_skip = self.skip1_proj(x1)
#         x1 = torch.cat([x1, x1_skip], dim=1)
#         x1 = self.fuse1(x1)

#         return self.final_conv(x4)



class JepaSegmentation(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        freeze_backbone: bool = True,
        dtype: torch.dtype = torch.float32,
        checkpoint_dir: str = "checkpoints",
    ):
        super().__init__()
        
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Backbone + Processor
        self.processor = AutoVideoProcessor.from_pretrained(Config.MODEL_NAME)
        
        self.backbone = AutoModel.from_pretrained(
            Config.MODEL_NAME,
            dtype=dtype,
            attn_implementation="sdpa"
        )
        
        if freeze_backbone:
            self.backbone.eval()
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Decoder
        self.decode_head = UNet3DDecoder(in_channels=1024, num_classes=num_classes).float()

        # self.best_metric = -float('inf')   # for saving the best model (e.g., Dice) // float('inf') is for loss

    def _reshape_features(self, features: torch.Tensor) -> torch.Tensor:
        B, N, D = features.shape
        tubelet_t = 2
        num_t = 64 // tubelet_t          # 32
        num_hw = N // num_t
        token_h = token_w = int(math.sqrt(num_hw))  # 16
        
        x = features.view(B, num_t, token_h, token_w, D)
        x = x.permute(0, 4, 1, 2, 3).contiguous()  # [B, D, T, H, W]
        return x

    def forward(self, video_batch):
       
        with torch.set_grad_enabled(self.training):
            # features = self.backbone.get_vision_features(**inputs)
            features = self.backbone.get_vision_features(pixel_values_videos = video_batch)
        
        x_3d = self._reshape_features(features)
        x_3d = x_3d.float()
        
        logits = self.decode_head(x_3d)   # [B, num_classes, 64, 256, 256]
        return logits