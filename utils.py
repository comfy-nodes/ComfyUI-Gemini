import os
from contextlib import contextmanager

import numpy as np
from PIL import Image
import torch


@contextmanager
def temporary_env_var(key: str, new_value: str | None):
    old_value = os.environ.get(key)
    if new_value:
        os.environ[key] = new_value
    try:
        yield
    finally:
        if old_value is not None:
            os.environ[key] = old_value
        elif key in os.environ:
            del os.environ[key]


def images_to_pillow(images: torch.Tensor | list[torch.Tensor]) -> list[Image.Image]:
    """Convert torch tensor(s) to a list of PIL Images.
    Supported inputs:
      - 4D NCHW or NHWC (batch)
      - 3D CHW or HWC with channels in {1,3,4}
      - 2D (grayscale) -> repeated to 3 channels (RGB-like)
    """

    def iter_tensors(obj):
        # Flatten input into an iterator of 2D/3D tensors
        if isinstance(obj, torch.Tensor):
            t = obj
            if t.ndim == 4:
                for i in range(t.shape[0]):
                    yield t[i]
            else:
                yield t
        elif isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                if not isinstance(item, torch.Tensor):
                    raise TypeError(f"[ComfyUI-Gemini] Expected Tensor in list, got {type(item)} at index {idx}")
                if item.ndim == 4:
                    for i in range(item.shape[0]):
                        yield item[i]
                else:
                    yield item
        else:
            raise TypeError(f"[ComfyUI-Gemini] Expected Tensor or list[Tensor], got {type(obj)}")

    def to_hwc_uint8(img: torch.Tensor) -> np.ndarray:
        # Bring to CPU and normalize shape to HWC with channels in {1,3,4}
        x = img.detach().cpu()
        if x.ndim == 2:
            # 2D grayscale -> repeat to 3 channels to match previous behavior
            x = x.unsqueeze(-1).repeat(1, 1, 3)
        elif x.ndim == 3:
            # CHW -> HWC if channel-first
            if x.shape[0] in (1, 3, 4):
                x = x.permute(1, 2, 0)
            elif x.shape[2] not in (1, 3, 4):
                raise ValueError(f"[ComfyUI-Gemini] Unsupported number of channels: {x.shape[2]}")
        else:
            raise ValueError(f"[ComfyUI-Gemini] Unsupported image shape: {tuple(x.shape)}")

        # Convert to float and normalize range
        if x.dtype != torch.float32:
            x = x.float()
        # If values look like 0..255, map to 0..1
        if x.max() > 1.0:
            x = x / 255.0

        arr = (x.clamp(0, 1) * 255.0).contiguous().numpy()
        return np.clip(arr, 0, 255).astype(np.uint8)

    pillow_images: list[Image.Image] = []
    for img in iter_tensors(images):
        arr = to_hwc_uint8(img)
        c = arr.shape[2]
        if c == 1:
            pillow_images.append(Image.fromarray(arr.squeeze(-1), mode="L"))
        elif c == 3:
            pillow_images.append(Image.fromarray(arr, mode="RGB"))
        elif c == 4:
            pillow_images.append(Image.fromarray(arr, mode="RGBA"))
        else:
            raise ValueError(f"[ComfyUI-Gemini] Unsupported channel count after conversion: {c}")
    return pillow_images
