"""Leaf lesion segmentation and affected-area estimates."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None


if nn is not None:
    class _DoubleConv(nn.Module):
        def __init__(self, input_channels, output_channels):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(output_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(output_channels),
                nn.ReLU(inplace=True),
            )

        def forward(self, inputs):
            return self.layers(inputs)


    class LesionUNet(nn.Module):
        """Binary U-Net; checkpoints must be trained for leaf-lesion masks."""

        def __init__(self):
            super().__init__()
            self.enc1 = _DoubleConv(3, 32)
            self.enc2 = _DoubleConv(32, 64)
            self.enc3 = _DoubleConv(64, 128)
            self.enc4 = _DoubleConv(128, 256)
            self.bottleneck = _DoubleConv(256, 512)
            self.pool = nn.MaxPool2d(2)
            self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
            self.dec4 = _DoubleConv(512, 256)
            self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
            self.dec3 = _DoubleConv(256, 128)
            self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
            self.dec2 = _DoubleConv(128, 64)
            self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
            self.dec1 = _DoubleConv(64, 32)
            self.output = nn.Conv2d(32, 1, 1)

        def forward(self, inputs):
            enc1 = self.enc1(inputs)
            enc2 = self.enc2(self.pool(enc1))
            enc3 = self.enc3(self.pool(enc2))
            enc4 = self.enc4(self.pool(enc3))
            center = self.bottleneck(self.pool(enc4))
            dec4 = self.dec4(torch.cat((self.up4(center), enc4), dim=1))
            dec3 = self.dec3(torch.cat((self.up3(dec4), enc3), dim=1))
            dec2 = self.dec2(torch.cat((self.up2(dec3), enc2), dim=1))
            dec1 = self.dec1(torch.cat((self.up1(dec2), enc1), dim=1))
            return self.output(dec1)


@lru_cache(maxsize=2)
def _load_unet(checkpoint_path, modified_time):
    del modified_time
    if torch is None:
        raise RuntimeError("PyTorch is required to load the lesion U-Net checkpoint.")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("state_dict", checkpoint.get("model_state_dict", checkpoint))
    else:
        state_dict = checkpoint
    model = LesionUNet()
    model.load_state_dict(state_dict)
    model.eval()
    model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    return model


def _read_hsv(rgb):
    if cv2 is not None:
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return np.asarray(Image.fromarray(rgb, mode="RGB").convert("HSV"))


def _clean_mask(mask, largest_component=True):
    mask = mask.astype(np.uint8)
    if cv2 is not None:
        kernel = np.ones((5, 5), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if largest_component and count > 1:
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            mask = (labels == largest).astype(np.uint8)
        return mask.astype(bool)

    return mask.astype(bool)


def _color_masks(rgb):
    hsv = _read_hsv(rgb)
    hue = hsv[:, :, 0].astype(np.int16)
    saturation = hsv[:, :, 1].astype(np.int16)
    value = hsv[:, :, 2].astype(np.int16)

    leaf_mask = _clean_mask((saturation >= 24) & (value >= 28))
    brown_or_yellow = ((hue <= 35) | (hue >= 170)) & (saturation >= 40)
    dark_spot = (value <= 55) & (saturation >= 24)
    lesion_mask = _clean_mask(
        leaf_mask & (brown_or_yellow | dark_spot),
        largest_component=False,
    )
    return leaf_mask, lesion_mask


def _unet_mask(rgb, checkpoint_path):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        return None
    model = _load_unet(
        str(checkpoint_path.resolve()),
        checkpoint_path.stat().st_mtime_ns,
    )
    device = next(model.parameters()).device
    small = Image.fromarray(rgb, mode="RGB").resize((256, 256), Image.Resampling.BILINEAR)
    tensor = torch.from_numpy(np.asarray(small, dtype=np.float32) / 255.0)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.sigmoid(logits)[0, 0].cpu().numpy()
    mask_image = Image.fromarray((probabilities >= 0.5).astype(np.uint8) * 255)
    return np.asarray(mask_image.resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST)) > 0


def analyze_lesions(image, unet_checkpoint=None):
    """Return a segmentation overlay and a color-area estimate for one leaf photo."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    height, width = rgb.shape[:2]
    scale = min(1.0, 768 / max(height, width))
    if scale < 1:
        analysis_image = Image.fromarray(rgb, mode="RGB").resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.Resampling.BILINEAR,
        )
        analysis_rgb = np.asarray(analysis_image, dtype=np.uint8)
    else:
        analysis_rgb = rgb

    leaf_mask, color_lesion_mask = _color_masks(analysis_rgb)
    try:
        lesion_mask = (
            _unet_mask(analysis_rgb, unet_checkpoint)
            if unet_checkpoint is not None
            else None
        )
        method = "U-Net" if lesion_mask is not None else (
            "OpenCV + NumPy color segmentation"
            if cv2 is not None
            else "NumPy/Pillow color segmentation (OpenCV unavailable)"
        )
    except Exception as exc:
        if cv2 is not None:
            method = "OpenCV + NumPy color segmentation (U-Net unavailable)"
        else:
            method = "NumPy/Pillow color segmentation (U-Net unavailable)"
        unet_error = str(exc)
        lesion_mask = None
    else:
        unet_error = None

    if lesion_mask is None:
        lesion_mask = color_lesion_mask
    else:
        lesion_mask = lesion_mask & leaf_mask

    leaf_pixels = int(leaf_mask.sum())
    lesion_pixels = int(lesion_mask.sum())
    valid_leaf = leaf_pixels >= max(64, int(analysis_rgb.shape[0] * analysis_rgb.shape[1] * 0.01))
    severity_percent = round(100 * lesion_pixels / leaf_pixels, 2) if valid_leaf else None

    overlay = analysis_rgb.copy()
    if lesion_pixels:
        overlay[lesion_mask] = (
            0.35 * overlay[lesion_mask] + 0.65 * np.array([255, 40, 40], dtype=np.float32)
        ).astype(np.uint8)
    if scale < 1:
        overlay = np.asarray(
            Image.fromarray(overlay, mode="RGB").resize((width, height), Image.Resampling.BILINEAR)
        )
    return {
        "overlay": Image.fromarray(overlay, mode="RGB"),
        "severity_percent": severity_percent,
        "leaf_pixels": leaf_pixels,
        "lesion_pixels": lesion_pixels,
        "method": method,
        "available": valid_leaf,
        "unet_error": unet_error,
    }
