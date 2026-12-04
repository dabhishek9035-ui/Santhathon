"""GPU Multi-Scale & Dihedral Test-Time Augmentation (TTA) returning averaged logits/probabilities."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _center_crop_resize(images: torch.Tensor, crop_fraction: float = 0.88) -> torch.Tensor:
    """Zoom-crop the center of (B, C, H, W) images to trim circular dermoscope vignettes."""
    _, _, h, w = images.shape
    new_h = max(1, int(round(h * crop_fraction)))
    new_w = max(1, int(round(w * crop_fraction)))
    top = (h - new_h) // 2
    left = (w - new_w) // 2
    cropped = images[:, :, top : top + new_h, left : left + new_w]
    return F.interpolate(cropped, size=(h, w), mode="bilinear", align_corners=False)


def _generate_tta_views(
    images: torch.Tensor,
    num_views: int = 8,
    use_multiscale: bool = True,
    crop_fraction: float = 0.88,
) -> list[torch.Tensor]:
    """Generate dihedral views plus optional center-crop zoomed views on GPU."""
    if num_views <= 1:
        return [images]

    views = [
        images,
        torch.flip(images, dims=[3]),
        torch.flip(images, dims=[2]),
        torch.flip(images, dims=[2, 3]),
    ]
    if num_views > 4:
        rot90 = torch.rot90(images, k=1, dims=[2, 3])
        views.extend(
            [
                rot90,
                torch.flip(rot90, dims=[3]),
                torch.flip(rot90, dims=[2]),
                torch.rot90(images, k=3, dims=[2, 3]),
            ]
        )
    views = views[:num_views]

    if use_multiscale and num_views >= 4:
        zoomed = _center_crop_resize(images, crop_fraction=crop_fraction)
        views.extend(
            [
                zoomed,
                torch.flip(zoomed, dims=[3]),
                torch.flip(zoomed, dims=[2]),
                torch.rot90(zoomed, k=1, dims=[2, 3]),
            ]
        )

    return views


@torch.inference_mode()
def predict_logits_with_tta(
    model: nn.Module,
    images: torch.Tensor,
    metadata: torch.Tensor | None = None,
    num_views: int = 8,
    use_multiscale: bool = True,
    use_amp: bool = True,
) -> torch.Tensor:
    """Average raw logits across multi-scale dihedral TTA views."""
    device_type = images.device.type
    amp_enabled = use_amp and device_type == "cuda"
    views = _generate_tta_views(
        images, num_views=num_views, use_multiscale=use_multiscale
    )

    logit_sum: torch.Tensor | None = None
    for view in views:
        with torch.amp.autocast(device_type=device_type, enabled=amp_enabled):
            logits = model(view, metadata).float()
        logit_sum = logits if logit_sum is None else logit_sum + logits

    assert logit_sum is not None
    return logit_sum / len(views)


@torch.inference_mode()
def predict_probs_with_tta(
    model: nn.Module,
    images: torch.Tensor,
    metadata: torch.Tensor | None = None,
    num_views: int = 8,
    use_multiscale: bool = True,
    temperature: float = 1.0,
    use_amp: bool = True,
) -> torch.Tensor:
    """Return temperature-scaled softmax probabilities from averaged TTA logits."""
    avg_logits = predict_logits_with_tta(
        model=model,
        images=images,
        metadata=metadata,
        num_views=num_views,
        use_multiscale=use_multiscale,
        use_amp=use_amp,
    )
    return torch.softmax(avg_logits / max(float(temperature), 1e-4), dim=1)
