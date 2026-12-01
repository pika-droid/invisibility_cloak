"""Core chroma-key vision primitives, camera helpers, and media utilities."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from numpy.typing import NDArray

WINDOW = "Invisibility Cloak"
MASK = "Cloth mask"
MINT = (185, 255, 65)
CORAL = (95, 105, 255)
WHITE = (245, 247, 250)
DARK = (25, 20, 18)

_MORPH_KERNEL_5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_MORPH_KERNEL_7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

U8Array = NDArray[np.uint8]
F32Array = NDArray[np.float32]


@dataclass(frozen=True)
class ColorKey:
    """HSV hue ranges (with wraparound support) and minimum S/V thresholds."""

    hue_ranges: tuple[tuple[int, int], ...]
    min_sat: int = 200
    min_val: int = 25
    name: str = "red"
    lab_red_boost: bool = False

    def with_thresholds(self, min_sat: int | None = None, min_val: int | None = None) -> ColorKey:
        return ColorKey(
            self.hue_ranges,
            self.min_sat if min_sat is None else max(0, min(255, int(min_sat))),
            self.min_val if min_val is None else max(0, min(255, int(min_val))),
            self.name,
            self.lab_red_boost,
        )


PRESETS: dict[str, ColorKey] = {
    "red": ColorKey(((0, 3), (175, 179)), min_sat=200, min_val=25, name="red", lab_red_boost=True),
    "green": ColorKey(((38, 85),), min_sat=110, min_val=40, name="green"),
    "blue": ColorKey(((95, 135),), min_sat=110, min_val=40, name="blue"),
}
DEFAULT_KEY = PRESETS["red"]


def key_from_bgr_patch(patch: U8Array, hue_tol: int = 10) -> ColorKey:
    """Build a ColorKey centered on the circular mean hue of a sampled BGR patch."""
    if patch.size == 0:
        raise ValueError("Sample patch is empty.")
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    chromatic = hsv[hsv[:, 1] >= 30]
    hue_samples = chromatic if chromatic.size > 0 else hsv

    # Circular mean for hue on [0, 179] using 2*hue in radians.
    angles = hue_samples[:, 0].astype(np.float32) * (2.0 * math.pi / 180.0)
    mean_angle = math.atan2(float(np.mean(np.sin(angles))), float(np.mean(np.cos(angles))))
    hue = round((mean_angle % (2.0 * math.pi)) * 180.0 / (2.0 * math.pi)) % 180
    sat = int(np.median(hsv[:, 1]))
    val = int(np.median(hsv[:, 2]))
    lo, hi = hue - hue_tol, hue + hue_tol
    if lo < 0:
        ranges: tuple[tuple[int, int], ...] = ((0, hi), (180 + lo, 179))
    elif hi > 179:
        ranges = ((0, hi - 180), (lo, 179))
    else:
        ranges = ((lo, hi),)
    return ColorKey(
        ranges,
        min_sat=max(40, sat - 60),
        min_val=max(20, val - 80),
        name="custom",
        lab_red_boost=(hue <= 10 or hue >= 170),
    )


def _filter_small_components(mask: U8Array, min_area: int) -> U8Array:
    if min_area <= 0:
        return mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return mask
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return np.where(keep[labels], np.uint8(255), np.uint8(0))


def cloth_alpha(
    frame: U8Array,
    key: ColorKey | None = None,
    *,
    half_res: bool = False,
    min_area: int = 0,
    lab_boost: bool = False,
) -> F32Array:
    """Detect target cloth color, clean the mask, and soften its edges for blending."""
    active_key = DEFAULT_KEY if key is None else key
    h, w = frame.shape[:2]
    scaled = half_res and min(h, w) >= 240
    work = (
        cv2.resize(frame, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
        if scaled
        else frame
    )
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    mask = np.zeros(work.shape[:2], dtype=np.uint8)
    for lo, hi in active_key.hue_ranges:
        part = cv2.inRange(hsv, (lo, active_key.min_sat, active_key.min_val), (hi, 255, 255))
        mask = cv2.bitwise_or(mask, part)
    if lab_boost and active_key.lab_red_boost:
        lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
        # High CIELAB a* catches shadowed/glared red folds where HSV saturation dips.
        a_min = max(145, 138 + (active_key.min_sat // 12))
        l_min = max(15, active_key.min_val // 2)
        lab_mask = cv2.inRange(lab, (l_min, a_min, 120), (255, 255, 255))
        mask = cv2.bitwise_or(mask, lab_mask)
    kernel = _MORPH_KERNEL_5 if scaled else _MORPH_KERNEL_7
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    area_thresh = max(1, min_area // 4) if (scaled and min_area > 0) else min_area
    mask = _filter_small_components(np.asarray(mask, dtype=np.uint8), area_thresh)
    alpha = mask.astype(np.float32) / np.float32(255.0)
    alpha = np.asarray(cv2.GaussianBlur(alpha, (5, 5), 0), dtype=np.float32)
    if scaled:
        alpha = np.asarray(
            cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR),
            dtype=np.float32,
        )
    return alpha


class AlphaSmoother:
    """Temporal EMA stabilizer that snaps on initial detection to avoid fade-in lag."""

    def __init__(self, blend: float = 0.65) -> None:
        self.blend = float(blend)
        self.previous: F32Array | None = None

    def reset(self) -> None:
        self.previous = None

    def update(self, alpha: F32Array) -> F32Array:
        alpha_f32 = alpha.astype(np.float32, copy=False)
        prev = self.previous
        if prev is None or prev.shape != alpha_f32.shape or float(np.max(prev)) == 0.0:
            self.previous = alpha_f32.copy()
            return alpha_f32
        smoothed = np.asarray(
            cv2.addWeighted(
                alpha_f32,
                self.blend,
                prev,
                1.0 - self.blend,
                0.0,
            ),
            dtype=np.float32,
        )
        self.previous = smoothed
        return smoothed


def composite(frame: U8Array, background: U8Array, alpha: F32Array) -> U8Array:
    """Alpha-composite background onto frame."""
    if background.shape != frame.shape or alpha.shape != frame.shape[:2]:
        raise ValueError("Background and mask must match the current camera frame.")
    if alpha.size == 0 or float(np.max(alpha)) <= 1e-4:
        return frame.copy()
    a = alpha.astype(np.float32, copy=False)[..., None]
    return np.asarray(
        np.clip(frame * (np.float32(1.0) - a) + background * a, 0, 255),
        dtype=np.uint8,
    )


class BackgroundCapture:
    """Bounded capture, driven by frame timestamps without blocking the camera."""

    def __init__(self, countdown: float = 7.0, samples: int = 20) -> None:
        self.countdown = float(countdown)
        self.samples = int(samples)
        self.deadline: float | None = None
        self.frames: deque[U8Array] = deque(maxlen=self.samples)
        self.background: U8Array | None = None

    @property
    def active(self) -> bool:
        return self.deadline is not None

    def start(self, now: float) -> None:
        self.deadline = now + self.countdown
        self.frames.clear()

    def update(self, frame: U8Array, now: float) -> bool:
        if self.deadline is None or now < self.deadline:
            return False
        if self.frames and self.frames[0].shape != frame.shape:
            self.frames.clear()
        self.frames.append(frame.copy())
        if len(self.frames) < self.samples:
            return False
        stack = np.stack(self.frames, axis=0)
        k = len(self.frames) // 2
        self.background = np.partition(stack, k, axis=0)[k].astype(np.uint8, copy=False)
        self.deadline = None
        self.frames.clear()
        return True

    def message(self, now: float) -> str:
        if self.deadline is None:
            return ""
        remaining = self.deadline - now
        if remaining > 0:
            return f"STEP OUT WITH CLOTH  /  {math.ceil(remaining)}"
        return f"KEEP ROOM EMPTY  /  {len(self.frames)}/{self.samples}"


def save_background(path: Path | str, background: U8Array) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), background):
        raise RuntimeError(f"Could not save background image to {target}")


def load_background(path: Path | str) -> U8Array:
    bg = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bg is None:
        raise RuntimeError(f"Could not load background image from {path}")
    return np.asarray(bg, dtype=np.uint8)


def chip(
    frame: U8Array,
    text: str,
    x: int,
    y: int,
    scale: float = 0.5,
    color: tuple[int, int, int] = MINT,
) -> None:
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    w, h = tw + 24, th + baseline + 20
    x, y = max(0, int(x)), max(0, int(y))
    roi = frame[y:min(y + h, frame.shape[0]), x:min(x + w, frame.shape[1])]
    if not roi.size:
        return
    cv2.addWeighted(roi, 0.18, np.full_like(roi, DARK), 0.82, 0, dst=roi)
    cv2.line(frame, (x, y), (x, y + roi.shape[0] - 1), color, 3)
    cv2.putText(
        frame,
        text,
        (x + 12, y + th + 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        WHITE,
        1,
        cv2.LINE_AA,
    )


def visible(window: str) -> bool:
    try:
        return float(cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE)) >= 1.0
    except cv2.error:
        return False


def camera_help(index: int, platform: str | None = None) -> str:
    plat = sys.platform if platform is None else platform
    base = f"Cannot read camera {index}. Close other camera apps or try --camera 1.\n"
    if plat == "darwin":
        return base + (
            "On macOS, enable Camera access for the launching app in "
            "System Settings > Privacy & Security > Camera, then restart that app."
        )
    if plat.startswith("win"):
        return base + (
            "On Windows, enable Camera access in "
            "Settings > Privacy & security > Camera and allow desktop apps."
        )
    return base + (
        "On Linux, check /dev/video* permissions and ensure your user is in the video group."
    )


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    """Open a VideoCapture device configured for low-latency 30 FPS capture."""
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    camera = cv2.VideoCapture(index, backend)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(camera_help(index))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    camera.set(cv2.CAP_PROP_FPS, 30)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return camera


class FpsMeter:
    """Exponential moving average FPS estimator."""

    def __init__(self, smoothing: float = 0.9) -> None:
        self._smoothing = float(smoothing)
        self._previous: float | None = None
        self.fps: float = 0.0

    def tick(self, now: float | None = None) -> float:
        t = time.perf_counter() if now is None else float(now)
        if self._previous is None:
            self._previous = t
            return self.fps
        current = 1.0 / max(t - self._previous, 1e-6)
        if self.fps == 0.0:
            self.fps = current
        else:
            self.fps = self._smoothing * self.fps + (1.0 - self._smoothing) * current
        self._previous = t
        return self.fps


def make_export_path(
    prefix: str = "cloak",
    ext: str = "png",
    export_dir: Path | str = Path("exports"),
) -> Path:
    """Return a collision-safe timestamped export path under ``export_dir``."""
    target_dir = Path(export_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    clean_ext = ext.lstrip(".")
    now = datetime.now()
    stamp = f"{now.strftime('%Y%m%d_%H%M%S')}_{now.microsecond // 1000:03d}"
    candidate = target_dir / f"{prefix}_{stamp}.{clean_ext}"
    counter = 1
    while candidate.exists():
        candidate = target_dir / f"{prefix}_{stamp}_{counter}.{clean_ext}"
        counter += 1
    return candidate


def self_test() -> None:
    frame = np.full((120, 160, 3), (35, 25, 20), dtype=np.uint8)
    frame[30:90, 40:120] = (0, 0, 220)
    background = np.full_like(frame, (140, 70, 30))
    alpha = cloth_alpha(frame)
    result = composite(frame, background, alpha)
    if not (
        np.array_equal(result[60, 80], background[60, 80])
        and np.array_equal(result[5, 5], frame[5, 5])
    ):
        raise RuntimeError("Synthetic cloak check failed.")
    print("PASS: red detection and background compositing; no camera opened.")
