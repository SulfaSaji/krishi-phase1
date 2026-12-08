"""Image decoding and normalisation, driven by the model's preprocess.json. Depends only on Pillow and NumPy."""
from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# Reject decompression bombs: a tiny file that expands to a huge bitmap.
Image.MAX_IMAGE_PIXELS = 40_000_000

MIN_SIDE = 64


class InvalidImageError(ValueError):
    """The upload is not a usable image. The message is safe to show to the farmer."""


@dataclass(frozen=True)
class ModelSpec:
    """How the training pipeline fed images to the network (from preprocess.json)."""

    input_name: str = "image"
    output_name: str = "logits"
    resize_to: int = 384  # shorter side is resized to this
    crop: int = 384  # then a centred square of this size is cut out
    mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    std: tuple[float, float, float] = (0.5, 0.5, 0.5)
    layout: str = "NCHW"

    @classmethod
    def load(cls, path: Path) -> "ModelSpec":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("channel_order", "RGB").upper() != "RGB":
            raise ValueError(f"{path}: only RGB channel order is supported")
        if raw.get("dtype", "float32") != "float32":
            raise ValueError(f"{path}: only float32 input is supported")
        layout = raw.get("layout", "NCHW").upper()
        if layout not in ("NCHW", "NHWC"):
            raise ValueError(f"{path}: layout must be NCHW or NHWC, got {layout!r}")
        d = cls()
        mean = tuple(float(v) for v in raw.get("mean", d.mean))
        std = tuple(float(v) for v in raw.get("std", d.std))
        if len(mean) != 3 or len(std) != 3 or min(std) <= 0:
            raise ValueError(f"{path}: mean and std need 3 values each, std > 0")
        resize_to = int(raw.get("resize_shorter_side_to", d.resize_to))
        crop = int(raw.get("center_crop", resize_to))
        if not 0 < crop <= resize_to:
            raise ValueError(f"{path}: center_crop must be between 1 and resize_shorter_side_to")
        return cls(
            input_name=raw.get("input_name", d.input_name),
            output_name=raw.get("output_name", d.output_name),
            resize_to=resize_to,
            crop=crop,
            mean=mean,  # type: ignore[arg-type]
            std=std,  # type: ignore[arg-type]
            layout=layout,
        )

    @property
    def input_shape(self) -> tuple[int, ...]:
        c = self.crop
        return (1, 3, c, c) if self.layout == "NCHW" else (1, c, c, 3)

    def describe(self) -> dict:
        return {
            "resize_shorter_side_to": self.resize_to,
            "center_crop": self.crop,
            "mean": list(self.mean),
            "std": list(self.std),
            "layout": self.layout,
        }


def decode_image(data: bytes, resize_to: int, crop: int) -> np.ndarray:
    """bytes -> float32 RGB array (crop, crop, 3), values 0..255.

    Matches the training transform: resize the shorter side to `resize_to`
    (bilinear, antialiased), then take a centred `crop` x `crop` square.
    Phone photos are 4000 px wide, so JPEGs are shrunk while decoding (`draft`),
    keeping at least twice the target size, which is much faster.
    """
    try:
        with Image.open(io.BytesIO(data)) as img:
            if min(img.size) < MIN_SIDE:
                raise InvalidImageError(
                    f"The photo is too small ({img.width}x{img.height}). Take a closer, larger photo of the leaf."
                )
            img.draft("RGB", (resize_to * 2, resize_to * 2))  # no-op for non-JPEG
            img = ImageOps.exif_transpose(img)  # honour the phone's rotation
            img = img.convert("RGB")
            w, h = img.size
            scale = resize_to / min(w, h)
            # Pillow's BILINEAR filter antialiases when shrinking, like torchvision's Resize(antialias=True).
            nw, nh = max(crop, round(w * scale)), max(crop, round(h * scale))
            img = img.resize((nw, nh), Image.Resampling.BILINEAR)
            left, top = (nw - crop) // 2, (nh - crop) // 2
            img = img.crop((left, top, left + crop, top + crop))
            return np.asarray(img, dtype=np.float32)
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError) as exc:
        raise InvalidImageError("Could not read the photo. Please send a clear JPG or PNG.") from exc


def normalize(arr: np.ndarray, spec: ModelSpec) -> np.ndarray:
    """0..255 HWC pixels -> (x/255 - mean) / std, still HWC."""
    mean = np.asarray(spec.mean, np.float32)
    std = np.asarray(spec.std, np.float32)
    return (arr / 255.0 - mean) / std


def to_batch(data: bytes, spec: ModelSpec) -> np.ndarray:
    """bytes -> model input of shape spec.input_shape, float32."""
    x = normalize(decode_image(data, spec.resize_to, spec.crop), spec)
    if spec.layout == "NCHW":
        x = x.transpose(2, 0, 1)
    return np.ascontiguousarray(x[np.newaxis], dtype=np.float32)
