"""AI background inpainting backend."""
from __future__ import annotations

import cv2
import numpy as np

from invisibility_cloak.core import F32Array, U8Array

_DILATE_KERNEL_11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))


class LamaInpainter:
    """No-countdown AI background inpainting using LaMa on GPU/CPU."""

    def __init__(self, device: str = "cpu") -> None:
        from simple_lama_inpainting import SimpleLama
        import torch

        self.device = device
        self.model = SimpleLama(device=torch.device(device))
        self._cached_bg: U8Array | None = None
        self._last_mask: U8Array | None = None
        self._frame_counter = 0

    def inpaint(self, frame: U8Array, alpha: F32Array, refresh_every: int = 4) -> U8Array:
        from PIL import Image

        h, w = frame.shape[:2]
        binary = (alpha > 0.25).astype(np.uint8) * 255
        if int(np.count_nonzero(binary)) < 16:
            return frame

        self._frame_counter += 1
        need_refresh = self._cached_bg is None or self._cached_bg.shape != frame.shape
        if (
            not need_refresh
            and self._last_mask is not None
            and (self._frame_counter % refresh_every) != 0
        ):
            inter = int(np.count_nonzero((binary > 0) & (self._last_mask > 0)))
            union = max(1, int(np.count_nonzero((binary > 0) | (self._last_mask > 0))))
            if (inter / union) > 0.85:
                assert self._cached_bg is not None
                return self._cached_bg

        dilated = cv2.dilate(binary, _DILATE_KERNEL_11)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result_pil = self.model(Image.fromarray(rgb), Image.fromarray(dilated))
        result_bgr = np.asarray(
            cv2.cvtColor(np.array(result_pil), cv2.COLOR_RGB2BGR),
            dtype=np.uint8,
        )
        if result_bgr.shape[:2] != (h, w):
            result_bgr = np.asarray(
                cv2.resize(result_bgr, (w, h), interpolation=cv2.INTER_LINEAR),
                dtype=np.uint8,
            )
        self._cached_bg = result_bgr
        self._last_mask = binary
        return result_bgr

    def close(self) -> None:
        self._cached_bg = None
        self._last_mask = None
