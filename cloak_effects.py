"""Pure NumPy/OpenCV vision refinements, creative effects, and recording utilities."""
from dataclasses import asdict
import json
from pathlib import Path
import time

import cv2
import numpy as np


def fit_hd(frame, max_w=1280, max_h=720):
    """Downscale frame proportionally so it fits within max_w x max_h."""
    h, w = frame.shape[:2]
    ratio = min(1.0, max_w / w, max_h / h)
    if ratio >= 1.0:
        return frame
    return cv2.resize(frame, (max(1, round(w * ratio)), max(1, round(h * ratio))))


def largest_component_mask(mask, min_area=0):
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


def bg_diff_gate(frame, background, mask, threshold=18):
    """Suppress mask detections on static pixels that already match the captured background."""
    if background is None or background.shape != frame.shape:
        return mask
    diff = np.max(np.abs(frame.astype(np.int16) - background.astype(np.int16)), axis=2)
    diff_blur = cv2.GaussianBlur(diff.astype(np.float32), (5, 5), 0)
    active = diff_blur >= float(threshold)
    if mask.dtype.kind == "f":
        return np.where(active, mask, np.float32(0.0)).astype(mask.dtype)
    return np.where(active, mask, np.uint8(0))


def skin_exclusion_mask(frame):
    """Return a uint8 mask (255 = warm skin/lip region) using YCrCb thresholds."""
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(ycrcb, (60, 133, 77), (255, 173, 127))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, kernel)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel)
    return skin


def apply_skin_guard(alpha, frame):
    """Zero out alpha inside detected skin regions."""
    skin = skin_exclusion_mask(frame) > 0
    if alpha.dtype.kind == "f":
        return np.where(skin, np.float32(0.0), alpha).astype(alpha.dtype)
    return np.where(skin, np.uint8(0), alpha)


def match_exposure(frame, background, alpha):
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
    return np.clip(matched, 0, 255).astype(np.uint8)


def estimate_camera_shift(frame, background, alpha=None):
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


def suppress_spill(frame, alpha, key=None):
    """Desaturate key-color reflection halo in the feathered boundary band (0.02 < alpha < 0.95)."""
    band = (alpha > 0.02) & (alpha < 0.95)
    if not np.any(band):
        return frame
    out = frame.copy()
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
    # Reduce saturation in transition band, stronger near alpha=0.5.
    weight = np.zeros_like(alpha, dtype=np.float32)
    weight[band] = 1.0 - np.abs(alpha[band] - 0.5) * 1.4
    weight = np.clip(weight, 0.0, 1.0)
    sat = hsv[:, :, 1].astype(np.float32)
    hsv[:, :, 1] = np.clip(sat * (1.0 - 0.65 * weight), 0, 255).astype(np.uint8)
    desat = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    out[band] = desat[band]
    return out


def _effect_invisible(frame, background, alpha, **_kwargs):
    a = alpha[..., None]
    inv = np.float32(1.0) - a
    return np.clip(frame * inv + background * a, 0, 255).astype(np.uint8)


def _effect_ghost(frame, background, alpha, *, opacity=0.7, **_kwargs):
    op = float(np.clip(opacity, 0.05, 1.0))
    a = (alpha * np.float32(op))[..., None]
    tint_w = (alpha * np.float32(0.35))[..., None]
    tinted = frame.astype(np.float32)
    tinted[:, :, 0] = np.clip(tinted[:, :, 0] * 1.15 + 15.0, 0, 255)
    tinted[:, :, 2] = tinted[:, :, 2] * 0.85
    blended_fg = frame * (np.float32(1.0) - tint_w) + tinted * tint_w
    return np.clip(blended_fg * (np.float32(1.0) - a) + background * a, 0, 255).astype(np.uint8)


def _effect_predator(frame, background, alpha, *, phase=0.0, **_kwargs):
    h, w = frame.shape[:2]
    gx = cv2.Sobel(alpha, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(alpha, cv2.CV_32F, 0, 1, ksize=5)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ripple = np.sin(yy * 0.18 + float(phase)) * 4.5 * alpha
    map_x = np.clip(xx + gx * 18.0 + ripple, 0, w - 1)
    map_y = np.clip(yy + gy * 18.0 + np.cos(xx * 0.14 + float(phase)) * 3.0 * alpha, 0, h - 1)
    warped_bg = cv2.remap(background, map_x, map_y, interpolation=cv2.INTER_LINEAR)
    grad_mag = np.clip(np.hypot(gx, gy) * 1.2, 0.0, 0.45)[..., None]
    warped_bg = np.clip(warped_bg.astype(np.float32) + grad_mag * 90.0, 0, 255).astype(np.uint8)
    a = alpha[..., None]
    return np.clip(frame * (np.float32(1.0) - a) + warped_bg * a, 0, 255).astype(np.uint8)


def _effect_edge_glow(frame, background, alpha, **_kwargs):
    a = alpha[..., None]
    base = frame * (np.float32(1.0) - a) + background * a
    binary = (alpha > 0.35).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    edge_raw = (cv2.dilate(binary, kernel) - cv2.erode(binary, kernel)).astype(np.float32) / 255.0
    edge = cv2.GaussianBlur(edge_raw, (9, 9), 0)
    glow_color = np.array([255.0, 230.0, 80.0], dtype=np.float32)
    return np.clip(base + edge[..., None] * glow_color * 0.85, 0, 255).astype(np.uint8)


_EFFECT_RENDERERS = {
    "invisible": _effect_invisible,
    "invisible (clean)": _effect_invisible,
    "ghost": _effect_ghost,
    "ghost (translucent)": _effect_ghost,
    "predator": _effect_predator,
    "predator shimmer": _effect_predator,
    "edge_glow": _effect_edge_glow,
    "edge glow": _effect_edge_glow,
    "edge glow (portal)": _effect_edge_glow,
}


def apply_effect(frame, background, alpha, effect_mode="invisible", *, opacity=0.7, phase=0.0):
    """Render the cloak composite using the selected visual effect mode."""
    if background.shape != frame.shape or alpha.shape != frame.shape[:2]:
        raise ValueError("Background and mask must match the current camera frame.")
    renderer = _EFFECT_RENDERERS.get((effect_mode or "invisible").lower())
    if renderer is None:
        raise ValueError(f"Unknown effect mode: {effect_mode}")
    return renderer(frame, background, alpha, opacity=opacity, phase=phase)


class _FfmpegWriter:
    """Thin wrapper around imageio_ffmpeg for WhatsApp/web-safe H.264 MP4 output."""

    def __init__(self, path, width, height, fps):
        import imageio_ffmpeg
        self._gen = imageio_ffmpeg.write_frames(
            str(path),
            (width, height),
            fps=fps,
            codec="libx264",
            pix_fmt_in="bgr24",
            pix_fmt_out="yuv420p",
            output_params=["-movflags", "+faststart", "-preset", "veryfast", "-crf", "20"],
        )
        self._gen.send(None)

    def write(self, frame):
        self._gen.send(np.ascontiguousarray(frame))

    def release(self):
        if self._gen is not None:
            self._gen.close()
            self._gen = None


class PacedVideoRecorder:
    """Constant-FPS H.264 MP4 recorder paced to wall-clock time so playback is real-time."""

    def __init__(self, path, width, height, fps=30.0, prefer_ffmpeg=True):
        self.path = Path(path)
        self.width = max(2, int(width) - (int(width) % 2))
        self.height = max(2, int(height) - (int(height) % 2))
        self.fps = max(10.0, float(fps))
        self.writer = None
        if prefer_ffmpeg:
            try:
                self.writer = _FfmpegWriter(self.path, self.width, self.height, self.fps)
            except Exception:
                self.writer = None
        if self.writer is None:
            cv_writer = cv2.VideoWriter(
                str(self.path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps,
                (self.width, self.height),
            )
            if not cv_writer.isOpened():
                cv_writer.release()
                raise RuntimeError(f"Could not open video writer for {self.path}")
            self.writer = cv_writer
        self.start_time = None
        self.frames_written = 0

    def write(self, frame, now=None):
        t = time.perf_counter() if now is None else float(now)
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height))
        if self.start_time is None:
            self.start_time = t
            self.writer.write(frame)
            self.frames_written = 1
            return 1
        target_frames = max(1, int(round((t - self.start_time) * self.fps)) + 1)
        count = 0
        # Cap catch-up repeats per call to avoid stalling on long pauses
        while self.frames_written < target_frames and count < 15:
            self.writer.write(frame)
            self.frames_written += 1
            count += 1
        return count

    def release(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None

    close = release


class PortalSource:
    """Custom image or looping video background source for Magic Portal mode."""

    def __init__(self, path):
        self.path = Path(path)
        self._image = None
        self._cap = None
        self._last_frame = None
        ext = self.path.suffix.lower()
        if ext in (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"):
            img = cv2.imread(str(self.path), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Could not load portal image: {self.path}")
            self._image = img
        else:
            cap = cv2.VideoCapture(str(self.path))
            if not cap.isOpened():
                cap.release()
                raise RuntimeError(f"Could not open portal video: {self.path}")
            self._cap = cap

    def read_frame(self, width, height):
        if self._image is not None:
            frame = self._image
        else:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    frame = self._last_frame
            if frame is None:
                raise RuntimeError(f"Portal video produced no frames: {self.path}")
            self._last_frame = frame
        if frame.shape[1] != width or frame.shape[0] != height:
            return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
        return frame.copy()

    def release(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def save_config(path, data):
    """Save UI/calibration settings to a JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serializable = dict(data)
    if "color_key" in serializable and hasattr(serializable["color_key"], "hue_ranges"):
        serializable["color_key"] = asdict(serializable["color_key"])
    target.write_text(json.dumps(serializable, indent=2), encoding="utf-8")


def load_config(path):
    """Load UI/calibration settings from a JSON file, returning {} if missing/invalid."""
    target = Path(path)
    if not target.exists():
        return {}
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
