"""Pure NumPy/OpenCV vision refinements, creative effects, and recording utilities."""
from __future__ import annotations

from collections.abc import Generator
from functools import lru_cache
import logging
from pathlib import Path
import time
from types import TracebackType
from typing import Any, Self

import cv2
import numpy as np
from numpy.typing import NDArray

from invisibility_cloak.config import EffectMode, load_config, save_config
from invisibility_cloak.core import ColorKey, F32Array, U8Array

_LOGGER = logging.getLogger("cloak.effects")

_SKIN_KERNEL_5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_GLOW_KERNEL_9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
_GLOW_COLOR = np.array([255.0, 230.0, 80.0], dtype=np.float32)


def fit_hd(frame: U8Array, max_w: int = 1280, max_h: int = 720) -> U8Array:
    """Downscale frame proportionally so it fits within max_w x max_h."""
    h, w = frame.shape[:2]
    ratio = min(1.0, max_w / w, max_h / h)
    if ratio >= 1.0:
        return frame
    return np.asarray(
        cv2.resize(
            frame,
            (max(1, round(w * ratio)), max(1, round(h * ratio))),
        ),
        dtype=np.uint8,
    )


def largest_component_mask(mask: NDArray[Any], min_area: int = 0) -> NDArray[Any]:
    """Keep only the largest connected component (above min_area) in a mask or alpha map."""
    is_float = mask.dtype.kind == "f"
    binary = (mask > 0.5).astype(np.uint8) * 255 if is_float else (mask > 0).astype(np.uint8) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return np.zeros_like(mask)
    areas = stats[1:, cv2.CC_STAT_AREA]
    best_idx = int(np.argmax(areas)) + 1
    if int(stats[best_idx, cv2.CC_STAT_AREA]) < max(1, int(min_area)):
        return np.zeros_like(mask)
    keep = labels == best_idx
    if is_float:
        return np.where(keep, mask, np.float32(0.0)).astype(mask.dtype)
    return np.where(keep, np.uint8(255), np.uint8(0))


def bg_diff_gate(
    frame: U8Array,
    background: U8Array | None,
    mask: NDArray[Any],
    threshold: int = 18,
) -> NDArray[Any]:
    """Suppress mask detections on static pixels that already match the captured background."""
    if background is None or background.shape != frame.shape:
        return mask
    diff = np.max(np.abs(frame.astype(np.int16) - background.astype(np.int16)), axis=2)
    diff_blur = cv2.GaussianBlur(diff.astype(np.float32), (5, 5), 0)
    active = diff_blur >= float(threshold)
    if mask.dtype.kind == "f":
        return np.where(active, mask, np.float32(0.0)).astype(mask.dtype)
    return np.where(active, mask, np.uint8(0))


def skin_exclusion_mask(frame: U8Array) -> U8Array:
    """Return a uint8 mask (255 = warm skin/lip region) using YCrCb thresholds."""
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(ycrcb, (60, 133, 77), (255, 173, 127))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, _SKIN_KERNEL_5)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, _SKIN_KERNEL_5)
    return np.asarray(skin, dtype=np.uint8)


def apply_skin_guard(alpha: NDArray[Any], frame: U8Array) -> NDArray[Any]:
    """Zero out alpha inside detected skin regions."""
    skin = skin_exclusion_mask(frame) > 0
    if alpha.dtype.kind == "f":
        return np.where(skin, np.float32(0.0), alpha).astype(alpha.dtype)
    return np.where(skin, np.uint8(0), alpha)


def match_exposure(frame: U8Array, background: U8Array | None, alpha: F32Array) -> U8Array | None:
    """Adjust background per-channel gain to match stationary non-cloak frame pixels."""
    if background is None or background.shape != frame.shape:
        return background
    stationary = alpha < 0.05
    if int(np.count_nonzero(stationary)) < max(100, int(0.03 * alpha.size)):
        return background
    frame_means = frame[stationary].mean(axis=0)
    bg_means = np.maximum(background[stationary].mean(axis=0), 1.0)
    gains = np.clip(frame_means / bg_means, 0.6, 1.6).astype(np.float32)
    matched = background.astype(np.float32) * gains[None, None, :]
    return np.asarray(np.clip(matched, 0, 255), dtype=np.uint8)


def estimate_camera_shift(
    frame: U8Array,
    background: U8Array | None,
    alpha: F32Array | None = None,
) -> tuple[float, float, float]:
    """Estimate global (dx, dy, magnitude) camera shift in pixels via phase correlation."""
    if background is None or background.shape != frame.shape:
        return 0.0, 0.0, 0.0
    g_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_bg = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if alpha is not None and alpha.shape == g_frame.shape:
        w = np.clip(1.0 - alpha, 0.0, 1.0).astype(np.float32)
        g_frame = g_frame * w + g_bg * (1.0 - w)
    (dx, dy), _ = cv2.phaseCorrelate(g_bg, g_frame)
    mag = float(np.hypot(dx, dy))
    return float(dx), float(dy), mag


def _hue_match_mask(hue_plane: U8Array, key: ColorKey, tol: int = 20) -> NDArray[np.bool_]:
    """Return boolean mask where hue is within ±tol of any key hue range (with wraparound)."""
    matched = np.zeros(hue_plane.shape, dtype=bool)
    for lo, hi in key.hue_ranges:
        ext_lo = lo - tol
        ext_hi = hi + tol
        if ext_lo < 0:
            matched |= (hue_plane <= ext_hi) | (hue_plane >= 180 + ext_lo)
        elif ext_hi > 179:
            matched |= (hue_plane >= ext_lo) | (hue_plane <= ext_hi - 180)
        else:
            matched |= (hue_plane >= ext_lo) & (hue_plane <= ext_hi)
    return matched


def suppress_spill(frame: U8Array, alpha: F32Array, key: ColorKey | None = None) -> U8Array:
    """Desaturate key-color reflection halo in the feathered boundary band (0.02 < alpha < 0.95)."""
    band = (alpha > 0.02) & (alpha < 0.95)
    if not np.any(band):
        return frame
    x, y, bw, bh = cv2.boundingRect(band.astype(np.uint8))
    if bw <= 0 or bh <= 0:
        return frame

    out = frame.copy()
    roi = out[y : y + bh, x : x + bw]
    band_roi = band[y : y + bh, x : x + bw]
    alpha_roi = alpha[y : y + bh, x : x + bw]
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    if key is not None:
        band_roi = band_roi & _hue_match_mask(
            np.asarray(hsv_roi[:, :, 0], dtype=np.uint8), key, tol=20
        )
        if not np.any(band_roi):
            return frame

    # Reduce saturation in transition band, stronger near alpha=0.5.
    weight = np.zeros_like(alpha_roi, dtype=np.float32)
    weight[band_roi] = 1.0 - np.abs(alpha_roi[band_roi] - 0.5) * 1.4
    weight = np.clip(weight, 0.0, 1.0)
    sat = hsv_roi[:, :, 1].astype(np.float32)
    hsv_roi[:, :, 1] = np.clip(sat * (1.0 - 0.65 * weight), 0, 255).astype(np.uint8)
    desat_roi = cv2.cvtColor(hsv_roi, cv2.COLOR_HSV2BGR)
    roi[band_roi] = desat_roi[band_roi]
    return out


def _effect_invisible(
    frame: U8Array,
    background: U8Array,
    alpha: F32Array,
    **_kwargs: Any,
) -> U8Array:
    if alpha.size == 0 or float(np.max(alpha)) <= 1e-4:
        return frame.copy()
    x, y, bw, bh = cv2.boundingRect((alpha > 1e-4).astype(np.uint8))
    if bw <= 0 or bh <= 0:
        return frame.copy()
    out = frame.copy()
    f_roi = frame[y : y + bh, x : x + bw]
    b_roi = background[y : y + bh, x : x + bw]
    a_roi = alpha[y : y + bh, x : x + bw, None]
    inv = np.float32(1.0) - a_roi
    out[y : y + bh, x : x + bw] = np.clip(f_roi * inv + b_roi * a_roi, 0, 255).astype(np.uint8)
    return out


def _effect_ghost(
    frame: U8Array,
    background: U8Array,
    alpha: F32Array,
    *,
    opacity: float = 0.7,
    **_kwargs: Any,
) -> U8Array:
    if alpha.size == 0 or float(np.max(alpha)) <= 1e-4:
        return frame.copy()
    op = float(np.clip(opacity, 0.05, 1.0))
    a = (alpha * np.float32(op))[..., None]
    tint_w = (alpha * np.float32(0.35))[..., None]
    tinted = frame.astype(np.float32)
    tinted[:, :, 0] = np.clip(tinted[:, :, 0] * 1.15 + 15.0, 0, 255)
    tinted[:, :, 2] = tinted[:, :, 2] * 0.85
    blended_fg = frame * (np.float32(1.0) - tint_w) + tinted * tint_w
    return np.asarray(
        np.clip(blended_fg * (np.float32(1.0) - a) + background * a, 0, 255),
        dtype=np.uint8,
    )


@lru_cache(maxsize=4)
def _coord_grid(height: int, width: int) -> tuple[F32Array, F32Array]:
    yy, xx = np.mgrid[0:height, 0:width]
    xx_f = xx.astype(np.float32)
    yy_f = yy.astype(np.float32)
    xx_f.setflags(write=False)
    yy_f.setflags(write=False)
    return xx_f, yy_f


def _effect_predator(
    frame: U8Array,
    background: U8Array,
    alpha: F32Array,
    *,
    phase: float = 0.0,
    **_kwargs: Any,
) -> U8Array:
    if alpha.size == 0 or float(np.max(alpha)) <= 1e-4:
        return frame.copy()
    h, w = frame.shape[:2]
    gx = cv2.Sobel(alpha, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(alpha, cv2.CV_32F, 0, 1, ksize=5)
    xx, yy = _coord_grid(h, w)
    ph = float(phase)
    ripple = np.sin(yy * 0.18 + ph) * 4.5 * alpha
    map_x = np.clip(xx + gx * 18.0 + ripple, 0, w - 1)
    map_y = np.clip(yy + gy * 18.0 + np.cos(xx * 0.14 + ph) * 3.0 * alpha, 0, h - 1)
    warped_bg = cv2.remap(background, map_x, map_y, interpolation=cv2.INTER_LINEAR)
    grad_mag = np.clip(np.hypot(gx, gy) * 1.2, 0.0, 0.45)[..., None]
    warped_bg = np.clip(warped_bg.astype(np.float32) + grad_mag * 90.0, 0, 255).astype(np.uint8)
    a = alpha[..., None]
    return np.asarray(
        np.clip(frame * (np.float32(1.0) - a) + warped_bg * a, 0, 255),
        dtype=np.uint8,
    )


def _effect_edge_glow(
    frame: U8Array,
    background: U8Array,
    alpha: F32Array,
    **_kwargs: Any,
) -> U8Array:
    if alpha.size == 0 or float(np.max(alpha)) <= 1e-4:
        return frame.copy()
    a = alpha[..., None]
    base = frame * (np.float32(1.0) - a) + background * a
    binary = (alpha > 0.35).astype(np.uint8) * 255
    dilated = cv2.dilate(binary, _GLOW_KERNEL_9)
    eroded = cv2.erode(binary, _GLOW_KERNEL_9)
    edge_raw = (dilated - eroded).astype(np.float32) / 255.0
    edge = cv2.GaussianBlur(edge_raw, (9, 9), 0)
    return np.asarray(
        np.clip(base + edge[..., None] * _GLOW_COLOR * 0.85, 0, 255),
        dtype=np.uint8,
    )


_EFFECT_RENDERERS = {
    EffectMode.INVISIBLE: _effect_invisible,
    EffectMode.GHOST: _effect_ghost,
    EffectMode.PREDATOR: _effect_predator,
    EffectMode.EDGE_GLOW: _effect_edge_glow,
}


def apply_effect(
    frame: U8Array,
    background: U8Array,
    alpha: F32Array,
    effect_mode: EffectMode | str = EffectMode.INVISIBLE,
    *,
    opacity: float = 0.7,
    phase: float = 0.0,
) -> U8Array:
    """Render the cloak composite using the selected visual effect mode."""
    if background.shape != frame.shape or alpha.shape != frame.shape[:2]:
        raise ValueError("Background and mask must match the current camera frame.")
    mode = EffectMode.parse(effect_mode or EffectMode.INVISIBLE)
    renderer = _EFFECT_RENDERERS[mode]
    return renderer(frame, background, alpha, opacity=opacity, phase=phase)


class _FfmpegWriter:
    """Thin wrapper around imageio_ffmpeg for WhatsApp/web-safe H.264 MP4 output."""

    def __init__(self, path: Path, width: int, height: int, fps: float) -> None:
        import imageio_ffmpeg

        self._gen: Generator[None, U8Array, None] | None = imageio_ffmpeg.write_frames(
            str(path),
            (width, height),
            fps=fps,
            codec="libx264",
            pix_fmt_in="bgr24",
            pix_fmt_out="yuv420p",
            output_params=["-movflags", "+faststart", "-preset", "veryfast", "-crf", "20"],
        )
        self._gen.send(None)

    def write(self, frame: U8Array) -> None:
        if self._gen is not None:
            self._gen.send(np.ascontiguousarray(frame))

    def release(self) -> None:
        if self._gen is not None:
            self._gen.close()
            self._gen = None


class PacedVideoRecorder:
    """Constant-FPS H.264 MP4 recorder paced to wall-clock time so playback is real-time."""

    def __init__(
        self,
        path: Path | str,
        width: int,
        height: int,
        fps: float = 30.0,
        prefer_ffmpeg: bool = True,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.width = max(2, int(width) - (int(width) % 2))
        self.height = max(2, int(height) - (int(height) % 2))
        self.fps = max(10.0, float(fps))
        self.writer: _FfmpegWriter | cv2.VideoWriter | None = None
        if prefer_ffmpeg:
            try:
                self.writer = _FfmpegWriter(self.path, self.width, self.height, self.fps)
            except Exception as exc:
                _LOGGER.warning(
                    "FFmpeg writer unavailable, falling back to mp4v: %s",
                    exc,
                    exc_info=True,
                )
                self.writer = None
        if self.writer is None:
            cv_writer = cv2.VideoWriter(
                str(self.path),
                cv2.VideoWriter.fourcc(*"mp4v"),
                self.fps,
                (self.width, self.height),
            )
            if not cv_writer.isOpened():
                cv_writer.release()
                raise RuntimeError(f"Could not open video writer for {self.path}")
            self.writer = cv_writer
        self.start_time: float | None = None
        self.frames_written = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        self.release()

    def write(self, frame: U8Array, now: float | None = None) -> int:
        if self.writer is None:
            raise RuntimeError("Cannot write to a closed PacedVideoRecorder.")
        t = time.perf_counter() if now is None else float(now)
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height)).astype(np.uint8, copy=False)
        if self.start_time is None:
            self.start_time = t
            self.writer.write(frame)
            self.frames_written = 1
            return 1
        target_frames = max(1, round((t - self.start_time) * self.fps) + 1)
        count = 0
        # Cap catch-up repeats per call to avoid stalling on long pauses
        while self.frames_written < target_frames and count < 15:
            self.writer.write(frame)
            self.frames_written += 1
            count += 1
        if self.frames_written < target_frames:
            uncompensated = target_frames - self.frames_written
            self.start_time += uncompensated / self.fps
        return count

    def release(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None

    close = release


class PortalSource:
    """Custom image or looping video background source for Magic Portal mode."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._image: U8Array | None = None
        self._cap: cv2.VideoCapture | None = None
        self._last_frame: U8Array | None = None
        ext = self.path.suffix.lower()
        if ext in (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"):
            img = cv2.imread(str(self.path), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Could not load portal image: {self.path}")
            self._image = np.asarray(img, dtype=np.uint8)
        else:
            cap = cv2.VideoCapture(str(self.path))
            if not cap.isOpened():
                cap.release()
                raise RuntimeError(f"Could not open portal video: {self.path}")
            self._cap = cap

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        self.release()

    def read_frame(self, width: int, height: int) -> U8Array:
        if self._image is not None:
            frame = self._image
        elif self._cap is not None:
            ok, raw = self._cap.read()
            if not ok or raw is None:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, raw = self._cap.read()
                if not ok or raw is None:
                    frame_opt = self._last_frame
                else:
                    frame_opt = np.asarray(raw, dtype=np.uint8)
            else:
                frame_opt = np.asarray(raw, dtype=np.uint8)
            if frame_opt is None:
                raise RuntimeError(f"Portal video produced no frames: {self.path}")
            frame = frame_opt
            self._last_frame = frame
        else:
            raise RuntimeError("PortalSource has already been released.")
        if frame.shape[1] != width or frame.shape[0] != height:
            return np.asarray(
                cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR),
                dtype=np.uint8,
            )
        return frame.copy()

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


__all__ = [
    "PacedVideoRecorder",
    "PortalSource",
    "apply_effect",
    "apply_skin_guard",
    "bg_diff_gate",
    "estimate_camera_shift",
    "fit_hd",
    "largest_component_mask",
    "load_config",
    "match_exposure",
    "save_config",
    "skin_exclusion_mask",
    "suppress_spill",
]
