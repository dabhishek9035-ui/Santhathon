"""Native torchvision EfficientNet-B0/B2 multimodal architecture with clinical metadata fusion."""

from __future__ import annotations

from typing import Iterator

import torch
import torch.nn as nn
from torchvision import models


def _build_backbone(
    backbone: str,
    pretrained: bool,
) -> tuple[nn.Module, int]:
    """Build a pretrained EfficientNet-B0 or EfficientNet-B2 feature extractor via torchvision."""
    name = backbone.strip().lower()
    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        net = models.efficientnet_b0(weights=weights)
        feat_dim = net.classifier[1].in_features
        net.classifier = nn.Identity()
        return net, feat_dim

    if name == "efficientnet_b2":
        weights = models.EfficientNet_B2_Weights.DEFAULT if pretrained else None
        net = models.efficientnet_b2(weights=weights)
        feat_dim = net.classifier[1].in_features
        net.classifier = nn.Identity()
        return net, feat_dim

    # Optional fallback to timm if installed and user requests another backbone
    try:
        import timm
    except ImportError as exc:
        raise ValueError(
            f"Backbone '{backbone}' requires 'timm' or use native 'efficientnet_b0' / 'efficientnet_b2'."
        ) from exc

    net = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
    return net, int(net.num_features)


class SkinLesionMultimodalNet(nn.Module):
    """Pretrained EfficientNet-B0/B2 backbone with optional clinical metadata fusion head."""

    def __init__(
        self,
        backbone: str = "efficientnet_b2",
        num_classes: int = 7,
        pretrained: bool = True,
        dropout: float = 0.35,
        drop_path_rate: float = 0.0,
        metadata_dim: int = 0,
        metadata_hidden_dim: int = 64,
        fusion_hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.num_classes = num_classes
        self.metadata_dim = metadata_dim
        self.use_metadata = metadata_dim > 0

        self.backbone, image_feat_dim = _build_backbone(backbone=backbone, pretrained=pretrained)

        if self.use_metadata:
            self.metadata_net = nn.Sequential(
                nn.Linear(metadata_dim, metadata_hidden_dim),
                nn.BatchNorm1d(metadata_hidden_dim),
                nn.SiLU(inplace=True),
                nn.Dropout(p=dropout * 0.5),
                nn.Linear(metadata_hidden_dim, metadata_hidden_dim),
                nn.SiLU(inplace=True),
            )
            fused_dim = image_feat_dim + metadata_hidden_dim
            self.classifier = nn.Sequential(
                nn.LayerNorm(fused_dim),
                nn.Dropout(p=dropout),
                nn.Linear(fused_dim, fusion_hidden_dim),
                nn.SiLU(inplace=True),
                nn.Dropout(p=dropout),
                nn.Linear(fusion_hidden_dim, num_classes),
            )
        else:
            self.metadata_net = None
            self.classifier = nn.Sequential(
                nn.LayerNorm(image_feat_dim),
                nn.Dropout(p=dropout),
                nn.Linear(image_feat_dim, num_classes),
            )

    def forward(
        self,
        images: torch.Tensor,
        metadata: torch.Tensor | None = None,
    ) -> torch.Tensor:
        img_features = self.backbone(images)
        if self.use_metadata and self.metadata_net is not None:
            if metadata is None:
                metadata = torch.zeros(
                    (images.size(0), self.metadata_dim),
                    dtype=img_features.dtype,
                    device=img_features.device,
                )
            meta_features = self.metadata_net(metadata)
            fused = torch.cat([img_features, meta_features], dim=1)
            return self.classifier(fused)
        return self.classifier(img_features)

    def backbone_parameters(self) -> Iterator[nn.Parameter]:
        return self.backbone.parameters()

    def head_parameters(self) -> Iterator[nn.Parameter]:
        if self.metadata_net is not None:
            yield from self.metadata_net.parameters()
        yield from self.classifier.parameters()


def build_model(
    backbone: str = "efficientnet_b2",
    num_classes: int = 7,
    pretrained: bool = True,
    dropout: float = 0.35,
    drop_path_rate: float = 0.0,
    metadata_dim: int = 0,
    metadata_hidden_dim: int = 64,
    fusion_hidden_dim: int = 256,
) -> SkinLesionMultimodalNet:
    """Create an EfficientNet-B0/B2 skin lesion classifier (image-only or multimodal)."""
    return SkinLesionMultimodalNet(
        backbone=backbone,
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout,
        drop_path_rate=drop_path_rate,
        metadata_dim=metadata_dim,
        metadata_hidden_dim=metadata_hidden_dim,
        fusion_hidden_dim=fusion_hidden_dim,
    )
