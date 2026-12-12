"""
Dual-Branch DINOv3 / DINOv2 Segmentation Model for Landslide4Sense-2022 (Runs R2–R7).

Architecture options:
- R2 (fusion_type="none"):
    Frozen DINOv3/DINOv2 takes RGB (resized 128->256 / 252) -> SimpleConvDecoder.
- R3, R5, R6, R7 (fusion_type="cross_attn"):
    Branch 1 (RGB): DINOv3/DINOv2 extracts dense spatial tokens F_rgb [B, D, h, w].
    Branch 2 (MS):  Lightweight CNN encodes multispectral channels (14ch = B1..B12+Slope+DEM
                    for R3/R6/R7, or 12ch = B1..B12 for R5) into F_ms [B, D, h, w] on the
                    exact same token grid (h, w).
    Fusion:         Multi-head Cross-Attention (Q = RGB tokens, K/V = MS tokens) + FFN.
    Decoder:        Progressive upsampling ConvDecoder -> [B, 2, 128, 128].
- R4 (fusion_type="concat"):
    Same dual-branch as R3, replacing Cross-Attention with channel Concat + 1x1 projection.
- R7 (unfreeze_last_k > 0):
    Unfreezes the last K transformer blocks of DINOv3/DINOv2 for partial fine-tuning.
- Automatic DINOv2 fallback:
    If DINOv3 weights are gated/unavailable on Hugging Face and `allow_dinov2_fallback=True`,
    seamlessly falls back to `vit_base_patch14_dinov2.lvd142m` and records `effective_backbone`.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

FALLBACK_DINOV2_BACKBONE = "vit_base_patch14_dinov2.lvd142m"


def _snap_img_size(backbone_name: str, img_size: int) -> int:
    """Ensure img_size is divisible by the ViT patch size (14 for DINOv2, 16 for DINOv3)."""
    patch_size = 14 if "patch14" in backbone_name else 16
    if img_size % patch_size == 0:
        return img_size
    snapped = (img_size // patch_size) * patch_size
    return max(patch_size, snapped)


class SmallMSCNN(nn.Module):
    """
    Lightweight CNN branch encoding multispectral + terrain bands (12ch or 14ch)
    into dense tokens matching DINOv3/DINOv2's spatial grid (h, w) and embedding dim D.
    """

    def __init__(self, in_channels: int, embed_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # 128 -> 64
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            # 64 -> 32
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            # 32 -> 16
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            # Project to DINO embedding dimension
            nn.Conv2d(256, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        feat = self.net(x)
        if feat.shape[-2:] != target_hw:
            feat = F.adaptive_avg_pool2d(feat, target_hw)
        return feat


class CrossAttentionFusion(nn.Module):
    """
    Cross-Attention token fusion: Q = RGB tokens (DINOv3), K/V = MS tokens (SmallMSCNN).
    When `radius` is set (e.g., radius=1 for R3'), applies a Chebyshev-distance local
    attention mask on the (h, w) token grid so each RGB token only attends to nearby MS tokens.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        radius: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.radius = radius
        self._mask_cache: Dict[Tuple[int, int, str], torch.Tensor] = {}

        # Pick valid head count dividing embed_dim
        while embed_dim % num_heads != 0 and num_heads > 1:
            num_heads //= 2

        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_ffn = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )

    def _get_local_mask(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        key = (h, w, str(device))
        if key not in self._mask_cache:
            ys = torch.arange(h, device=device)
            xs = torch.arange(w, device=device)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            gy = gy.reshape(-1)
            gx = gx.reshape(-1)
            dist = torch.maximum((gy[:, None] - gy[None, :]).abs(), (gx[:, None] - gx[None, :]).abs())
            # True = masked / blocked in nn.MultiheadAttention
            self._mask_cache[key] = dist > int(self.radius)
        return self._mask_cache[key]

    def forward(self, f_rgb: torch.Tensor, f_ms: torch.Tensor) -> torch.Tensor:
        b, d, h, w = f_rgb.shape
        q = f_rgb.flatten(2).transpose(1, 2)     # [B, HW, D]
        kv = f_ms.flatten(2).transpose(1, 2)     # [B, HW, D]

        attn_mask = self._get_local_mask(h, w, f_rgb.device) if self.radius is not None else None
        attn_out, _ = self.cross_attn(
            query=self.norm_q(q),
            key=self.norm_kv(kv),
            value=self.norm_kv(kv),
            attn_mask=attn_mask,
            need_weights=False,
        )
        x = q + attn_out
        x = x + self.ffn(self.norm_ffn(x))
        return x.transpose(1, 2).reshape(b, d, h, w)


class ConcatFusion(nn.Module):
    """Baseline fusion for R4: channel concatenation of RGB & MS grids + projection."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )

    def forward(self, f_rgb: torch.Tensor, f_ms: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([f_rgb, f_ms], dim=1))


class SimpleConvDecoder(nn.Module):
    """Clean progressive upsampling segmentation decoder from token grid to 128x128."""

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 256,
        num_classes: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(in_channels, hidden_dim, kernel_size=2, stride=2),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(hidden_dim, hidden_dim // 2, kernel_size=2, stride=2),
            nn.BatchNorm2d(hidden_dim // 2),
            nn.GELU(),
        )
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(hidden_dim // 2, hidden_dim // 4, kernel_size=2, stride=2),
            nn.BatchNorm2d(hidden_dim // 4),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden_dim // 4, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, target_size: tuple[int, int]) -> torch.Tensor:
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        logits = self.head(x)
        if logits.shape[-2:] != target_size:
            logits = F.interpolate(logits, size=target_size, mode="bilinear", align_corners=False)
        return logits


class DINOv3SegmentationModel(nn.Module):
    """
    Unified DINOv3 / DINOv2 segmentation model covering runs R2 through R7.
    """

    def __init__(
        self,
        backbone_name: str = "vit_small_patch16_dinov3.lvd1689m",
        in_channels: int = 14,
        num_classes: int = 2,
        img_size: int = 256,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        unfreeze_last_k: int = 0,
        fusion_type: str = "cross_attn",  # "none" (R2), "cross_attn" (R3,R3',R5,R6,R7), "concat" (R4,R8)
        attn_radius: Optional[int] = None,  # Chebyshev radius for local cross-attn (R3': radius=1)
        decoder_dim: int = 256,
        rgb_indices: Sequence[int] = (3, 2, 1),
        allow_dinov2_fallback: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.fusion_type = fusion_type.lower()
        self.attn_radius = attn_radius
        self.rgb_indices = list(rgb_indices)
        self.freeze_backbone = freeze_backbone
        self.unfreeze_last_k = unfreeze_last_k

        # Load requested DINOv3 backbone, with optional automatic fallback to DINOv2 if gated
        effective_backbone = backbone_name
        effective_img_size = _snap_img_size(effective_backbone, img_size)
        try:
            self.backbone = timm.create_model(
                effective_backbone,
                pretrained=pretrained,
                features_only=True,
                img_size=effective_img_size,
                out_indices=(-1,),
            )
        except Exception as exc:
            if allow_dinov2_fallback and "dinov3" in backbone_name.lower():
                print(
                    f"[WARNING] Could not load gated DINOv3 '{backbone_name}' ({exc}).\n"
                    f"[FALLBACK] Automatically switching to DINOv2: '{FALLBACK_DINOV2_BACKBONE}'."
                )
                effective_backbone = FALLBACK_DINOV2_BACKBONE
                effective_img_size = _snap_img_size(effective_backbone, img_size)
                self.backbone = timm.create_model(
                    effective_backbone,
                    pretrained=pretrained,
                    features_only=True,
                    img_size=effective_img_size,
                    out_indices=(-1,),
                )
            else:
                raise

        self.effective_backbone = effective_backbone
        self.img_size = effective_img_size
        embed_dim = self.backbone.feature_info.channels()[-1]

        # Apply freeze / partial unfreeze policy
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

            if unfreeze_last_k > 0:
                self._unfreeze_last_k_blocks(unfreeze_last_k)

        # Build MS-CNN + Fusion branch for R3–R7
        if self.fusion_type == "none":
            self.ms_branch = None
            self.fusion = None
        elif self.fusion_type == "cross_attn":
            self.ms_branch = SmallMSCNN(in_channels=in_channels, embed_dim=embed_dim)
            self.fusion = CrossAttentionFusion(
                embed_dim=embed_dim, num_heads=8, radius=attn_radius
            )
        elif self.fusion_type == "concat":
            self.ms_branch = SmallMSCNN(in_channels=in_channels, embed_dim=embed_dim)
            self.fusion = ConcatFusion(embed_dim=embed_dim)
        else:
            raise ValueError(
                f"Unsupported fusion_type '{fusion_type}'. Choose 'none', 'cross_attn', or 'concat'."
            )

        self.decoder = SimpleConvDecoder(
            in_channels=embed_dim,
            hidden_dim=decoder_dim,
            num_classes=num_classes,
        )

    def _unfreeze_last_k_blocks(self, k: int) -> None:
        """Unfreeze the last k transformer blocks (and final norm) inside timm FeatureListNet."""
        blocks = None
        if hasattr(self.backbone, "blocks"):
            blocks = self.backbone.blocks
        elif hasattr(self.backbone, "model") and hasattr(self.backbone.model, "blocks"):
            blocks = self.backbone.model.blocks

        if blocks is not None:
            for blk in list(blocks)[-k:]:
                for p in blk.parameters():
                    p.requires_grad = True

        for norm_attr in ("norm", "fc_norm"):
            mod = getattr(self.backbone, norm_attr, None)
            if mod is None and hasattr(self.backbone, "model"):
                mod = getattr(self.backbone.model, norm_attr, None)
            if isinstance(mod, nn.Module):
                for p in mod.parameters():
                    p.requires_grad = True

    def train(self, mode: bool = True) -> "DINOv3SegmentationModel":
        super().train(mode)
        # Keep fully frozen backbone in eval() so DropPath/Dropout stay disabled
        if self.freeze_backbone and self.unfreeze_last_k == 0:
            self.backbone.eval()
        return self

    def _extract_rgb(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 3:
            return x
        return x[:, self.rgb_indices, :, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_size = x.shape[-2:]
        rgb = self._extract_rgb(x)

        if rgb.shape[-2:] != (self.img_size, self.img_size):
            rgb = F.interpolate(
                rgb, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False
            )

        fully_frozen = self.freeze_backbone and self.unfreeze_last_k == 0
        if fully_frozen:
            with torch.no_grad():
                f_rgb = self.backbone(rgb)[-1]
        else:
            f_rgb = self.backbone(rgb)[-1]

        if self.fusion is not None and self.ms_branch is not None:
            f_ms = self.ms_branch(x, target_hw=f_rgb.shape[-2:])
            fused = self.fusion(f_rgb, f_ms)
        else:
            fused = f_rgb

        return self.decoder(fused, target_size=orig_size)


class MSOnlySegmentationModel(nn.Module):
    """
    R9 Ablation: SmallMSCNN (14ch) + SimpleConvDecoder WITHOUT DINOv3 backbone.
    Directly quantifies how much DINOv3 contributes to R4 (Concat).
    """

    def __init__(
        self,
        in_channels: int = 14,
        num_classes: int = 2,
        embed_dim: int = 384,
        decoder_dim: int = 256,
        grid_size: int = 16,
        **kwargs,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.grid_size = grid_size
        self.effective_backbone = "ms_cnn_only"
        self.img_size = 128

        self.ms_branch = SmallMSCNN(in_channels=in_channels, embed_dim=embed_dim)
        self.decoder = SimpleConvDecoder(
            in_channels=embed_dim,
            hidden_dim=decoder_dim,
            num_classes=num_classes,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_size = x.shape[-2:]
        f_ms = self.ms_branch(x, target_hw=(self.grid_size, self.grid_size))
        return self.decoder(f_ms, target_size=orig_size)
