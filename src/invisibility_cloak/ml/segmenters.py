"""ML segmentation and depth estimation backends."""
from __future__ import annotations

from contextlib import suppress
from typing import Any

import cv2
import numpy as np

from invisibility_cloak.core import F32Array, U8Array
from invisibility_cloak.ml.registry import (
    SELFIE_MODEL_URL,
    _ensure_cached_file,
    resolve_weight_path,
)


def _feather_mask(binary_mask: np.ndarray[Any, Any], ksize: int = 5) -> F32Array:
    alpha = (binary_mask > 0).astype(np.float32)
    return np.asarray(cv2.GaussianBlur(alpha, (ksize, ksize), 0), dtype=np.float32)


def _prepare_half_res_inputs(
    processor: Any,
    frame: U8Array,
    device: str,
) -> tuple[dict[str, Any], tuple[int, int]]:
    """Resize BGR frame to half-res RGB ndarray and move processor tensors to device."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    inputs = processor(images=rgb, return_tensors="pt")
    return {k: v.to(device) for k, v in inputs.items()}, (h, w)


class SAMClickSegmenter:
    """Click-to-track any object/cloth using Ultralytics SAM 2 Tiny."""

    def __init__(self, device: str = "cpu", model_name: str = "sam2_t.pt") -> None:
        from ultralytics import SAM

        self.device = device
        self.model = SAM(resolve_weight_path(model_name))
        with suppress(Exception):
            self.model.to(device)
        self.point: tuple[int, int] | None = None
        self.last_box: list[int] | None = None
        self._anchor_area: int | None = None

    def set_point(self, x: int, y: int) -> None:
        self.point = (int(x), int(y))
        self.last_box = None
        self._anchor_area = None

    def clear(self) -> None:
        self.point = None
        self.last_box = None
        self._anchor_area = None

    def close(self) -> None:
        self.clear()

    def segment(self, frame: U8Array) -> F32Array | None:
        if self.point is None and self.last_box is None:
            return None
        h, w = frame.shape[:2]
        kwargs: dict[str, Any] = {"verbose": False, "device": self.device}
        if self.last_box is not None:
            kwargs["bboxes"] = [self.last_box]
        else:
            assert self.point is not None
            kwargs["points"] = [[self.point[0], self.point[1]]]
            kwargs["labels"] = [1]

        results = self.model(frame, **kwargs)
        if not results or results[0].masks is None or len(results[0].masks.data) == 0:
            if self.last_box is not None and self.point is not None:
                self.last_box = None
                self._anchor_area = None
            return np.zeros((h, w), dtype=np.float32)

        mask_tensor = results[0].masks.data[0]
        mask_np = (
            mask_tensor.detach().cpu().numpy()
            if hasattr(mask_tensor, "detach")
            else np.asarray(mask_tensor)
        )
        if mask_np.shape != (h, w):
            mask_np = cv2.resize(mask_np.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        binary = (mask_np > 0.5).astype(np.uint8)
        ys, xs = np.where(binary > 0)
        area = len(xs)
        if area > 0:
            if self._anchor_area is None:
                self._anchor_area = area
            elif self.point is not None and (
                area > self._anchor_area * 4 or area < max(1, self._anchor_area // 6)
            ):
                # Severe mask drift: re-anchor on the user's clicked point next frame.
                self.last_box = None
                self._anchor_area = None
                return _feather_mask(binary, 5)
            pad = 12
            self.last_box = [
                max(0, int(xs.min()) - pad),
                max(0, int(ys.min()) - pad),
                min(w - 1, int(xs.max()) + pad),
                min(h - 1, int(ys.max()) + pad),
            ]
        elif self.last_box is not None and self.point is not None:
            self.last_box = None
            self._anchor_area = None
        return _feather_mask(binary, 5)


class TextPromptSegmenter:
    """Text-prompted object segmentation via YOLO-World + GrabCut refinement."""

    def __init__(self, device: str = "cpu", model_name: str = "yolov8s-worldv2.pt") -> None:
        from ultralytics import YOLOWorld

        self.device = device
        self.model = YOLOWorld(resolve_weight_path(model_name))
        with suppress(Exception):
            self.model.to(device)
        self.prompt = "blanket"
        self.model.set_classes([self.prompt])

    def set_prompt(self, text: str) -> None:
        cleaned = (text or "").strip() or "blanket"
        if cleaned != self.prompt:
            self.prompt = cleaned
            self.model.set_classes([self.prompt])

    def close(self) -> None:
        return None

    def segment(self, frame: U8Array) -> F32Array:
        h, w = frame.shape[:2]
        results: Any = self.model.predict(frame, conf=0.25, verbose=False, device=self.device)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return np.zeros((h, w), dtype=np.float32)

        out_mask = np.zeros((h, w), dtype=np.uint8)
        if results[0].masks is not None and len(results[0].masks.data) > 0:
            for m in results[0].masks.data:
                m_np = m.detach().cpu().numpy() if hasattr(m, "detach") else np.asarray(m)
                if m_np.shape != (h, w):
                    m_np = cv2.resize(
                        m_np.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR
                    )
                out_mask = np.maximum(out_mask, (m_np > 0.5).astype(np.uint8))
            return _feather_mask(out_mask, 5)

        # Refine bounding boxes with fast GrabCut at half-res for crisp object mask.
        small = cv2.resize(frame, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]
        small_mask = np.zeros((sh, sw), dtype=np.uint8)
        boxes = results[0].boxes.xyxy.detach().cpu().numpy()
        for x1, y1, x2, y2 in boxes[:3]:
            rx1 = max(1, int(x1 * 0.5))
            ry1 = max(1, int(y1 * 0.5))
            rx2 = min(sw - 2, int(x2 * 0.5))
            ry2 = min(sh - 2, int(y2 * 0.5))
            if rx2 - rx1 < 8 or ry2 - ry1 < 8:
                continue
            gc_mask = np.zeros((sh, sw), dtype=np.uint8)
            bgd = np.zeros((1, 65), dtype=np.float64)
            fgd = np.zeros((1, 65), dtype=np.float64)
            try:
                cv2.grabCut(
                    small,
                    gc_mask,
                    (rx1, ry1, rx2 - rx1, ry2 - ry1),
                    bgd,
                    fgd,
                    2,
                    cv2.GC_INIT_WITH_RECT,
                )
                fg = np.where(
                    (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
                    np.uint8(1),
                    np.uint8(0),
                )
                small_mask = np.maximum(small_mask, fg)
            except cv2.error:
                small_mask[ry1:ry2, rx1:rx2] = 1
        out_mask_f = cv2.resize(
            small_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR
        )
        return _feather_mask(out_mask_f > 0.5, 5)


class PersonSegmenter:
    """Cloth-free full-person segmentation using MediaPipe."""

    def __init__(self) -> None:
        import mediapipe as mp

        self._mp = mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "selfie_segmentation"):
            self._mode = "solutions"
            self._seg: Any = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
            return

        from mediapipe.tasks.python import BaseOptions, vision

        model_path = _ensure_cached_file("selfie_segmenter.tflite", SELFIE_MODEL_URL)
        options = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            output_confidence_masks=True,
        )
        self._mode = "tasks"
        self._seg = vision.ImageSegmenter.create_from_options(options)

    def segment(self, frame: U8Array) -> F32Array:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self._mode == "solutions":
            res = self._seg.process(rgb)
            if res.segmentation_mask is None:
                return np.zeros(frame.shape[:2], dtype=np.float32)
            mask = np.clip(res.segmentation_mask.astype(np.float32), 0.0, 1.0)
            return np.asarray(cv2.GaussianBlur(mask, (5, 5), 0), dtype=np.float32)

        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self._seg.segment(mp_img)
        if not res.confidence_masks:
            return np.zeros(frame.shape[:2], dtype=np.float32)
        raw = np.squeeze(res.confidence_masks[-1].numpy_view()).astype(np.float32)
        return np.asarray(
            cv2.GaussianBlur(np.clip(raw, 0.0, 1.0), (5, 5), 0),
            dtype=np.float32,
        )

    def close(self) -> None:
        if hasattr(self, "_seg") and self._seg is not None:
            close_fn = getattr(self._seg, "close", None)
            if callable(close_fn):
                close_fn()
            self._seg = None


class ClothingSegmenter:
    """Part-based clothing segmentation (hides shirt/jacket/pants, keeps head/hands)."""

    CLOTH_LABELS = (4, 5, 6, 7, 8, 17)

    def __init__(
        self,
        device: str = "cpu",
        model_id: str = "mattmdjaga/segformer_b2_clothes",
    ) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

        self.torch = torch
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(model_id).to(device)
        self.model.eval()

    def segment(self, frame: U8Array) -> F32Array:
        inputs, (h, w) = _prepare_half_res_inputs(self.processor, frame, self.device)
        with self.torch.no_grad():
            logits = self.model(**inputs).logits
            up = self.torch.nn.functional.interpolate(
                logits, size=(h, w), mode="bilinear", align_corners=False
            )
            preds = up.argmax(dim=1)[0].detach().cpu().numpy()
        return _feather_mask(np.isin(preds, self.CLOTH_LABELS).astype(np.uint8), 5)

    def close(self) -> None:
        return None


class DepthGatedDetector:
    """Depth Anything V2 Small depth estimator for distance-gated masking."""

    def __init__(
        self,
        device: str = "cpu",
        model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
    ) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.torch = torch
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device)
        self.model.eval()

    def estimate_closeness(self, frame: U8Array) -> F32Array:
        """Return float32 map in [0, 1] where 1.0 is closest and 0.0 is farthest."""
        inputs, (h, w) = _prepare_half_res_inputs(self.processor, frame, self.device)
        with self.torch.no_grad():
            depth = self.model(**inputs).predicted_depth
            depth = self.torch.nn.functional.interpolate(
                depth.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False
            ).squeeze()
        d = np.asarray(depth.detach().cpu().numpy(), dtype=np.float32)
        d_min, d_max = float(np.min(d)), float(np.max(d))
        if d_max - d_min < 1e-6:
            return np.ones((h, w), dtype=np.float32)
        return np.asarray((d - d_min) / (d_max - d_min), dtype=np.float32)

    def gate_alpha(self, frame: U8Array, alpha: F32Array, depth_cutoff: float = 0.55) -> F32Array:
        """Keep only alpha pixels whose relative closeness >= (1.0 - depth_cutoff)."""
        closeness = self.estimate_closeness(frame)
        min_closeness = 1.0 - float(np.clip(depth_cutoff, 0.05, 1.0))
        return np.where(closeness >= min_closeness, alpha, np.float32(0.0)).astype(np.float32)

    def close(self) -> None:
        return None
