"""V-JEPA 2.1 ViT-B/16 (384) encoder + segmentation decoder on dense patch tokens."""

import math
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

PATCH = 16
TUBELET = 2
EMBED_DIM = 768
# layers that have their own LayerNorm in the 2.1 encoder (norms_block); usable as out_layers
VITB_HIER_LAYERS = [2, 5, 8, 11]


def load_vjepa21(repo, ckpt_path, arch="vitb"):
    """Build the encoder with the official hub entrypoint (`vjepa2_1_vit_base_384` / `vjepa2_1_vit_large_384`)
    and load `ema_encoder` weights from a local checkpoint (the hub URL in the repo points to localhost)."""
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from src.hub import backbones

    entry = {"vitb": "vjepa2_1_vit_base_384", "vitl": "vjepa2_1_vit_large_384"}[arch]
    encoder, predictor = getattr(backbones, entry)(pretrained=False)
    del predictor
    _clean_backbone_key = backbones._clean_backbone_key
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    encoder.load_state_dict(_clean_backbone_key(state["ema_encoder"]), strict=True)
    return encoder


def load_vjepa21_vitb(repo, ckpt_path):
    return load_vjepa21(repo, ckpt_path, "vitb")


class LoRALinear(nn.Module):
    """Frozen nn.Linear + trainable low-rank update (B @ A) * alpha / rank; B starts at zero (= base model)."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scale


def add_lora(encoder, rank, alpha):
    """LoRA on the attention qkv and output projections of every encoder block."""
    for blk in encoder.blocks:
        blk.attn.qkv = LoRALinear(blk.attn.qkv, rank, alpha)
        blk.attn.proj = LoRALinear(blk.attn.proj, rank, alpha)


def _init_prior_bias(conv, prior=0.01):
    # masks cover ~1% of pixels: start from "background everywhere" instead of p=0.5
    nn.init.constant_(conv.bias, -math.log((1 - prior) / prior))


class LinearSegHead(nn.Module):
    """Linear probe: BatchNorm + 1x1 conv over concatenated patch tokens, then x16 bilinear."""

    def __init__(self, in_dim, n_layers, num_classes):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_dim * n_layers)
        self.conv = nn.Conv2d(in_dim * n_layers, num_classes, kernel_size=1)
        _init_prior_bias(self.conv)

    def forward(self, feats, image):
        logits = self.conv(self.bn(torch.cat(feats, dim=1)))
        return F.interpolate(logits, size=image.shape[-2:], mode="bilinear", align_corners=False)


def conv_bn_relu(cin, cout, k=3, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class ResidualConvUnit(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.body = nn.Sequential(nn.ReLU(), nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch),
                                  nn.ReLU(), nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch))

    def forward(self, x):
        return x + self.body(x)


class FusionBlock(nn.Module):
    """DPT fusion: add the skip (same resolution), refine, upsample x2."""

    def __init__(self, ch):
        super().__init__()
        self.skip_rcu = ResidualConvUnit(ch)
        self.rcu = ResidualConvUnit(ch)
        self.out = nn.Conv2d(ch, ch, 1)

    def forward(self, x, skip=None):
        if skip is not None:
            x = x + self.skip_rcu(skip)
        x = self.rcu(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.out(x)


class DPTLiteDecoder(nn.Module):
    """Light DPT-style decoder: 4 encoder layers (24x24 tokens each) are reassembled into a
    pyramid 96/48/24/12, fused top-down with x2 upsampling (12 -> 24 -> 48 -> 96 -> 192),
    concatenated with a shallow conv stem of the raw target frame (192, recovers thin edges
    such as A/B-lines), then x2 to the input size."""

    def __init__(self, in_dim, num_classes, ch=128, stem_ch=32):
        super().__init__()
        self.proj = nn.ModuleList([nn.Conv2d(in_dim, ch, 1) for _ in range(4)])
        self.resize = nn.ModuleList([
            nn.ConvTranspose2d(ch, ch, 4, stride=4),     # layer 2  -> 96
            nn.ConvTranspose2d(ch, ch, 2, stride=2),     # layer 5  -> 48
            nn.Identity(),                               # layer 8  -> 24
            nn.Conv2d(ch, ch, 3, stride=2, padding=1),   # layer 11 -> 12
        ])
        self.fuse = nn.ModuleList([FusionBlock(ch) for _ in range(4)])
        self.stem = nn.Sequential(conv_bn_relu(3, stem_ch, stride=2), conv_bn_relu(stem_ch, stem_ch))
        self.head = nn.Sequential(conv_bn_relu(ch + stem_ch, ch // 2), conv_bn_relu(ch // 2, ch // 2))
        self.cls = nn.Conv2d(ch // 2, num_classes, 1)
        _init_prior_bias(self.cls)

    def forward(self, feats, image):
        f = [rs(pj(x)) for x, pj, rs in zip(feats, self.proj, self.resize)]
        x = self.fuse[3](f[3])         # 12 -> 24
        x = self.fuse[2](x, f[2])      # 24 -> 48
        x = self.fuse[1](x, f[1])      # 48 -> 96
        x = self.fuse[0](x, f[0])      # 96 -> 192
        x = self.head(torch.cat([x, self.stem(image)], dim=1))
        x = F.interpolate(x, size=image.shape[-2:], mode="bilinear", align_corners=False)
        return self.cls(x)


class VJEPASeg(nn.Module):
    """V-JEPA 2.1 encoder (frozen or last K blocks trainable) -> tokens of the annotated frame
    -> decoder -> logits at the input resolution.

    Input video (B, 3, T, S, S). T == 1 uses the image tokenizer of 2.1, T >= 2 the video
    tokenizer (tubelet 2): the frame at clip position t is covered by temporal token slot t // 2.
    """

    def __init__(self, encoder, num_classes, decoder="linear", feat_layers=None, unfreeze_last_blocks=0,
                 lora_rank=0, lora_alpha=None):
        super().__init__()
        self.encoder = encoder
        hier = list(encoder.hierarchical_layers)  # ViT-B [2, 5, 8, 11], ViT-L [5, 11, 17, 23]
        if decoder == "dpt":
            feat_layers = hier
        self.feat_layers = feat_layers or [len(encoder.blocks) - 1]
        assert all(l in hier for l in self.feat_layers), f"feat_layers must be in {hier}"
        # out_layers returns LayerNorm-ed outputs of the selected blocks (the last one = default output)
        self.encoder.out_layers = list(self.feat_layers)
        if decoder == "dpt":
            self.head = DPTLiteDecoder(encoder.embed_dim, num_classes)
        else:
            self.head = LinearSegHead(encoder.embed_dim, len(self.feat_layers), num_classes)

        for p in self.encoder.parameters():
            p.requires_grad = False
        self.unfreeze_last_blocks = unfreeze_last_blocks
        if unfreeze_last_blocks > 0:
            for blk in self.encoder.blocks[-unfreeze_last_blocks:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.encoder.norms_block.parameters():
                p.requires_grad = True
        self.lora_rank = lora_rank
        if lora_rank > 0:
            add_lora(self.encoder, lora_rank, lora_alpha or lora_rank)  # new LoRA params are trainable
        self.encoder_trainable = unfreeze_last_blocks > 0 or lora_rank > 0

    def train(self, mode=True):
        super().train(mode)
        if self.unfreeze_last_blocks == 0:
            self.encoder.eval()  # frozen or LoRA: no dropout/drop-path in the encoder
        return self

    def tokens(self, video):
        """List of (B, N, D) token tensors, one per selected layer."""
        with torch.set_grad_enabled(self.encoder_trainable and self.training):
            return self.encoder(video)

    def features(self, video, target_t):
        B, _, T, H, W = video.shape
        h, w = H // PATCH, W // PATCH
        slot = 0 if T == 1 else target_t // TUBELET
        out = []
        for tok in self.tokens(video):
            tok = tok.view(B, tok.shape[1] // (h * w), h, w, -1)
            out.append(tok[:, slot].permute(0, 3, 1, 2).float())  # (B, D, h, w)
        return out

    def forward(self, video, target_t):
        feats = self.features(video, target_t)
        with torch.autocast("cuda", enabled=False):
            return self.head(feats, video[:, :, target_t].float())

    def forward_multi(self, video, ts):
        """Decode several clip positions per sample from one encoder pass.
        ts: (B, K) clip positions, -1 = padding. Returns logits (N, C, S, S) for the N valid (b, k) in row-major order."""
        B, _, T, H, W = video.shape
        h, w = H // PATCH, W // PATCH
        b_idx, k_idx = (ts >= 0).nonzero(as_tuple=True)
        t = ts[b_idx, k_idx]
        slot = torch.zeros_like(t) if T == 1 else t // TUBELET
        feats = []
        for tok in self.tokens(video):
            tok = tok.view(B, tok.shape[1] // (h * w), h, w, -1)
            feats.append(tok[b_idx, slot].permute(0, 3, 1, 2).float())  # (N, D, h, w)
        image = video.permute(0, 2, 1, 3, 4)[b_idx, t].float()  # (N, 3, S, S)
        with torch.autocast("cuda", enabled=False):
            return self.head(feats, image)


class AttentiveClassifier(nn.Module):
    """Attentive probe (as in the V-JEPA evaluations): one learned query per class cross-attends to all tokens of
    the clip (all temporal slots, the hierarchical layers concatenated), then a residual MLP and one logit per class."""

    def __init__(self, in_dim, n_layers, num_classes, dim=768, heads=12):
        super().__init__()
        self.proj = nn.Linear(in_dim * n_layers, dim)
        self.norm = nn.LayerNorm(dim)
        self.queries = nn.Parameter(torch.randn(1, num_classes, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.out_norm = nn.LayerNorm(dim)
        self.weight = nn.Parameter(torch.randn(num_classes, dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, feats):
        x = self.norm(self.proj(torch.cat(feats, dim=-1)))  # (B, N, dim)
        q = self.queries.expand(x.shape[0], -1, -1)
        q = q + self.attn(q, x, x, need_weights=False)[0]
        q = q + self.mlp(q)
        return (self.out_norm(q) * self.weight).sum(-1) + self.bias  # (B, num_classes)


class VJEPACls(nn.Module):
    """V-JEPA 2.1 encoder (frozen, optional LoRA) -> tokens of the whole clip -> attentive probe -> class logits."""

    def __init__(self, encoder, num_classes, lora_rank=0, lora_alpha=None):
        super().__init__()
        self.encoder = encoder
        hier = list(encoder.hierarchical_layers)
        self.encoder.out_layers = hier
        self.head = AttentiveClassifier(encoder.embed_dim, len(hier), num_classes)
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.lora_rank = lora_rank
        if lora_rank > 0:
            add_lora(self.encoder, lora_rank, lora_alpha or lora_rank)
        self.encoder_trainable = lora_rank > 0

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()  # frozen or LoRA: no dropout/drop-path in the encoder
        return self

    def forward(self, video):
        with torch.set_grad_enabled(self.encoder_trainable and self.training):
            feats = self.encoder(video)
        with torch.autocast("cuda", enabled=False):
            return self.head([f.float() for f in feats])
