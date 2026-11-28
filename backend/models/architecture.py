"""
LungAI – Deep Learning Architectures for Joint Lung Lesion Segmentation & 3-Class Classification

Output Classes:
  0 -> Benign
  1 -> Malignant
  2 -> Indeterminate

Includes:
1. Lightweight Working Architecture: ResNet50UNetJointModel
   - Pretrained ResNet50 encoder backbone
   - U-Net skip-connection segmentation decoder (produces 1x256x256 binary lesion mask)
   - Multi-layer classification head on bottleneck + masked ROI features (produces 3-class softmax probabilities)
2. Advanced Proposed Architecture: HybridCNNSwinLungModel
   - Dual-branch encoder: ResNet50 (local texture & density) + Swin Transformer (global spatial context)
   - Cross-Scale Feature Fusion Module
   - U-Net Segmentation Decoder + 3-Class Classification Head
3. GradCAMExtractor:
   - Computes target-class gradient-weighted activation maps from the final convolutional layer.
"""

from typing import Tuple, Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False

CLASS_NAMES = ["Benign", "Malignant", "Indeterminate"]


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetUpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ResNet50UNetJointModel(nn.Module):
    """
    Lightweight First Working Version:
    Combined ResNet50 Encoder + U-Net Segmentation Decoder + 3-Class Softmax Classification Head.
    """

    def __init__(self, num_classes: int = 3, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)

        # Encoder stages
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # 64, H/2
        self.pool = backbone.maxpool
        self.enc1 = backbone.layer1  # 256, H/4
        self.enc2 = backbone.layer2  # 512, H/8
        self.enc3 = backbone.layer3  # 1024, H/16
        self.enc4 = backbone.layer4  # 2048, H/32 (target layer for Grad-CAM)

        # U-Net Segmentation Decoder
        self.up4 = UNetUpBlock(2048, 1024, 512)
        self.up3 = UNetUpBlock(512, 512, 256)
        self.up2 = UNetUpBlock(256, 256, 128)
        self.up1 = UNetUpBlock(128, 64, 64)
        self.final_up = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.seg_head = nn.Sequential(
            ConvBlock(32, 32),
            nn.Conv2d(32, 1, kernel_size=1),
        )

        # Classification Head (fuses global bottleneck features + mask-weighted attention pooling)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(2048, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.35),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        s0 = self.stem(x)          # (B, 64, 128, 128)
        s1 = self.enc1(self.pool(s0))  # (B, 256, 64, 64)
        s2 = self.enc2(s1)         # (B, 512, 32, 32)
        s3 = self.enc3(s2)         # (B, 1024, 16, 16)
        bottleneck = self.enc4(s3) # (B, 2048, 8, 8)

        # Segmentation branch
        d4 = self.up4(bottleneck, s3)
        d3 = self.up3(d4, s2)
        d2 = self.up2(d3, s1)
        d1 = self.up1(d2, s0)
        d0 = self.final_up(d1)
        seg_logits = self.seg_head(d0)
        seg_mask = torch.sigmoid(seg_logits)

        # Mask-guided feature weighting for classification
        down_mask = F.interpolate(seg_mask.detach(), size=bottleneck.shape[-2:], mode="bilinear", align_corners=False)
        attended_feat = bottleneck * (1.0 + down_mask)
        pooled = self.global_pool(attended_feat).flatten(1)
        cls_logits = self.classifier(pooled)
        cls_probs = F.softmax(cls_logits, dim=-1)

        return {
            "seg_logits": seg_logits,
            "seg_mask": seg_mask,
            "cls_logits": cls_logits,
            "cls_probs": cls_probs,
            "bottleneck_features": bottleneck,
        }


class HybridCNNSwinLungModel(nn.Module):
    """
    Proposed Advanced Architecture:
    Hybrid CNN (ResNet50 local texture/density branch) + Swin Transformer (global spatial branch)
    with Feature Fusion, U-Net Segmentation Decoder, and 3-Class Classification Head.
    """

    def __init__(self, num_classes: int = 3, pretrained: bool = True):
        super().__init__()
        self.cnn_branch = ResNet50UNetJointModel(num_classes=num_classes, pretrained=pretrained)

        if HAS_TIMM:
            self.swin_branch = timm.create_model(
                "swin_tiny_patch4_window7_224",
                pretrained=pretrained,
                num_classes=0,
                global_pool="avg",
            )
            swin_dim = self.swin_branch.num_features
        else:
            self.swin_branch = None
            swin_dim = 0

        fusion_in_dim = 2048 + swin_dim
        self.fusion_classifier = nn.Sequential(
            nn.Linear(fusion_in_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        cnn_out = self.cnn_branch(x)
        cnn_pooled = F.adaptive_avg_pool2d(cnn_out["bottleneck_features"], (1, 1)).flatten(1)

        if self.swin_branch is not None:
            x_224 = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            swin_feat = self.swin_branch(x_224)
            fused = torch.cat([cnn_pooled, swin_feat], dim=1)
        else:
            fused = cnn_pooled

        cls_logits = self.fusion_classifier(fused)
        cls_probs = F.softmax(cls_logits, dim=-1)

        return {
            "seg_logits": cnn_out["seg_logits"],
            "seg_mask": cnn_out["seg_mask"],
            "cls_logits": cls_logits,
            "cls_probs": cls_probs,
        }


class GradCAMExtractor:
    """
    Computes Grad-CAM heatmaps from the last convolutional block (enc4) of ResNet50UNetJointModel.
    Note: Heatmap highlights regions of highest gradient-weighted activation (model attention),
    not clinical proof of malignancy.
    """

    def __init__(self, model: ResNet50UNetJointModel):
        self.model = model
        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None

        target_layer = self.model.enc4[-1]
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate_heatmap(self, input_tensor: torch.Tensor, target_class: Optional[int] = None) -> Tuple[torch.Tensor, int]:
        self.model.zero_grad()
        out = self.model(input_tensor)
        logits = out["cls_logits"]

        if target_class is None:
            target_class = int(torch.argmax(logits, dim=1).item())

        score = logits[:, target_class].sum()
        score.backward()

        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam_min, cam_max = cam.min(), cam.max()
        if (cam_max - cam_min) > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        return cam.squeeze(), target_class
