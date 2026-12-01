"""Live invisibility cloak using a clean background and configurable chroma key."""
import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

WINDOW = "Invisibility Cloak"
MASK = "Cloth mask"
MINT = (185, 255, 65)
CORAL = (95, 105, 255)
WHITE = (245, 247, 250)
DARK = (25, 20, 18)


@dataclass(frozen=True)
class ColorKey:
    """HSV hue ranges (with wraparound support) and minimum S/V thresholds."""
    hue_ranges: tuple[tuple[int, int], ...]
    min_sat: int = 200
    min_val: int = 25
    name: str = "red"
    lab_red_boost: bool = False

    def with_thresholds(self, min_sat=None, min_val=None):
        return ColorKey(
            self.hue_ranges,
            self.min_sat if min_sat is None else max(0, min(255, int(min_sat))),
            self.min_val if min_val is None else max(0, min(255, int(min_val))),
            self.name,
            self.lab_red_boost,
        )


PRESETS = {
    "red": ColorKey(((0, 3), (175, 179)), min_sat=200, min_val=25, name="red", lab_red_boost=True),
    "green": ColorKey(((38, 85),), min_sat=110, min_val=40, name="green"),
    "blue": ColorKey(((95, 135),), min_sat=110, min_val=40, name="blue"),
}
DEFAULT_KEY = PRESETS["red"]


def key_from_bgr_patch(patch, hue_tol=10):
    """Build a ColorKey centered on the median HSV of a sampled BGR patch."""
    if patch.size == 0:
        raise ValueError("Sample patch is empty.")
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    # Circular median/mean for hue on [0, 179] using 2*hue in radians.
    angles = hsv[:, 0].astype(np.float32) * (2.0 * math.pi / 180.0)
    mean_angle = math.atan2(float(np.mean(np.sin(angles))), float(np.mean(np.cos(angles))))
    hue = round((mean_angle % (2.0 * math.pi)) * 180.0 / (2.0 * math.pi)) % 180
    sat = int(np.median(hsv[:, 1]))
    val = int(np.median(hsv[:, 2]))
    lo, hi = hue - hue_tol, hue + hue_tol
    if lo < 0:
        ranges = ((0, hi), (180 + lo, 179))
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


def _filter_small_components(mask, min_area):
    if min_area <= 0:
        return mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return mask
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return np.where(keep[labels], np.uint8(255), np.uint8(0))


def cloth_alpha(frame, key=None, *, half_res=False, min_area=0, lab_boost=False):
    """Detect target cloth color, clean the mask, and soften its edges for blending."""
    key = DEFAULT_KEY if key is None else key
    h, w = frame.shape[:2]
    scaled = half_res and min(h, w) >= 240
    work = cv2.resize(frame, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA) if scaled else frame
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    mask = np.zeros(work.shape[:2], dtype=np.uint8)
    for lo, hi in key.hue_ranges:
        part = cv2.inRange(hsv, (lo, key.min_sat, key.min_val), (hi, 255, 255))
        mask = cv2.bitwise_or(mask, part)
    if lab_boost and key.lab_red_boost:
        lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
        # High CIELAB a* catches shadowed/glared red folds where HSV saturation dips.
        a_min = max(145, 138 + (key.min_sat // 12))
        l_min = max(15, key.min_val // 2)
        lab_mask = cv2.inRange(lab, (l_min, a_min, 120), (255, 255, 255))
        mask = cv2.bitwise_or(mask, lab_mask)
    ksize = 5 if scaled else 7
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    area_thresh = max(1, min_area // 4) if (scaled and min_area > 0) else min_area
    mask = _filter_small_components(mask, area_thresh)
    alpha = mask.astype(np.float32) / 255
    alpha = cv2.GaussianBlur(alpha, (5, 5), 0)
    if scaled:
        alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
    return alpha


class AlphaSmoother:
    """Temporal EMA stabilizer that snaps on initial detection to avoid fade-in lag."""
    def __init__(self, blend=0.65):
        self.blend = blend
        self.previous = None

    def reset(self):
        self.previous = None

    def update(self, alpha):
        if self.previous is None or self.previous.shape != alpha.shape or float(self.previous.max()) == 0.0:
            self.previous = alpha.copy()
            return alpha
        smoothed = self.blend * alpha + (1.0 - self.blend) * self.previous
        self.previous = smoothed
        return smoothed


def composite(frame, background, alpha):
    if background.shape != frame.shape or alpha.shape != frame.shape[:2]:
        raise ValueError("Background and mask must match the current camera frame.")
    a = alpha[..., None]
    return np.clip(
        frame * (np.float32(1.0) - a) + background * a, 0, 255
    ).astype(np.uint8)


class BackgroundCapture:
    """Bounded capture, driven by frame timestamps without blocking the camera."""
    def __init__(self, countdown=7.0, samples=20):
        self.countdown = countdown
        self.samples = samples
        self.deadline = None
        self.frames = deque(maxlen=samples)
        self.background = None

    @property
    def active(self):
        return self.deadline is not None

    def start(self, now):
        self.deadline = now + self.countdown
        self.frames.clear()

    def update(self, frame, now):
        if not self.active or now < self.deadline:
            return False
        if self.frames and self.frames[0].shape != frame.shape:
            self.frames.clear()
        self.frames.append(frame.copy())
        if len(self.frames) < self.samples:
            return False
        self.background = np.median(np.stack(self.frames), axis=0).astype(np.uint8)
        self.deadline = None
        self.frames.clear()
        return True

    def message(self, now):
        if not self.active:
            return ""
        remaining = self.deadline - now
        if remaining > 0:
            return f"STEP OUT WITH CLOTH  /  {math.ceil(remaining)}"
        return f"KEEP ROOM EMPTY  /  {len(self.frames)}/{self.samples}"


def save_background(path, background):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), background):
        raise RuntimeError(f"Could not save background image to {target}")


def load_background(path):
    bg = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bg is None:
        raise RuntimeError(f"Could not load background image from {path}")
    return bg


def chip(frame, text, x, y, scale=0.5, color=MINT):
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    w, h = tw + 24, th + baseline + 20
    x, y = max(0, int(x)), max(0, int(y))
    roi = frame[y:min(y + h, frame.shape[0]), x:min(x + w, frame.shape[1])]
    if not roi.size:
        return
    cv2.addWeighted(roi, 0.18, np.full_like(roi, DARK), 0.82, 0, dst=roi)
    cv2.line(frame, (x, y), (x, y + roi.shape[0] - 1), color, 3)
    cv2.putText(frame, text, (x + 12, y + th + 9), cv2.FONT_HERSHEY_SIMPLEX,
                scale, WHITE, 1, cv2.LINE_AA)


def visible(window):
    try:
        return cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def _attach_mouse(window, callback):
    try:
        cv2.setMouseCallback(window, callback)
    except cv2.error:
        pass


def _attach_trackbars(window, key):
    try:
        cv2.createTrackbar("Min S", window, key.min_sat, 255, lambda _: None)
        cv2.createTrackbar("Min V", window, key.min_val, 255, lambda _: None)
    except cv2.error:
        pass


def _read_trackbars(window, key):
    try:
        min_sat = cv2.getTrackbarPos("Min S", window)
        min_val = cv2.getTrackbarPos("Min V", window)
        if min_sat >= 0 and min_val >= 0:
            return key.with_thresholds(min_sat=min_sat, min_val=min_val)
    except cv2.error:
        pass
    return key


def camera_help(index, platform=None):
    plat = sys.platform if platform is None else platform
    base = f"Cannot read camera {index}. Close other camera apps or try --camera 1.\n"
    if plat == "darwin":
        return base + ("On macOS, enable Camera access for the launching app in "
                       "System Settings > Privacy & Security > Camera, then restart that app.")
    if plat.startswith("win"):
        return base + ("On Windows, enable Camera access in "
                       "Settings > Privacy & security > Camera and allow desktop apps.")
    return base + "On Linux, check /dev/video* permissions and ensure your user is in the video group."


def self_test():
    frame = np.full((120, 160, 3), (35, 25, 20), dtype=np.uint8)
    frame[30:90, 40:120] = (0, 0, 220)
    background = np.full_like(frame, (140, 70, 30))
    alpha = cloth_alpha(frame)
    result = composite(frame, background, alpha)
    if not (np.array_equal(result[60, 80], background[60, 80]) and
            np.array_equal(result[5, 5], frame[5, 5])):
        raise RuntimeError("Synthetic cloak check failed.")
    print("PASS: red detection and background compositing; no camera opened.")


def _open_recorder(width, height, fps=30.0):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(f"cloak_{stamp}.mp4")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), max(10.0, fps), (width, height))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Could not open video writer for {path}")
    return writer, path


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280, help="requested camera width")
    parser.add_argument("--height", type=int, default=720, help="requested camera height")
    parser.add_argument("--countdown", type=float, default=7, help="seconds to leave the frame")
    parser.add_argument("--samples", type=int, default=20, help="background frames to combine")
    parser.add_argument("--color", choices=sorted(PRESETS), default="red", help="cloth color preset")
    parser.add_argument("--min-area", type=int, default=300, help="minimum cloth blob area in pixels")
    parser.add_argument("--shadow-boost", action="store_true", help="boost shadowed red detection via CIELAB")
    parser.add_argument("--no-half-res", action="store_true", help="run mask detection at full resolution")
    parser.add_argument("--no-smooth", action="store_true", help="disable temporal alpha smoothing")
    parser.add_argument("--save-bg", type=str, default=None, help="save captured background image to path")
    parser.add_argument("--load-bg", type=str, default=None, help="load saved background image from path")
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--classic", action="store_true", help="launch classic OpenCV HighGUI window")
    parser.add_argument("--download-models", action="store_true", help="pre-download all ML weights and exit")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.width < 160 or args.height < 120:
        parser.error("camera dimensions must be at least 160 x 120")
    if not math.isfinite(args.countdown) or not 0 <= args.countdown <= 60:
        parser.error("countdown must be between 0 and 60 seconds")
    if not 1 <= args.samples <= 60:
        parser.error("samples must be between 1 and 60")
    if args.min_area < 0:
        parser.error("min-area must be non-negative")
    return args


def _open_camera(args):
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    camera = cv2.VideoCapture(args.camera, backend)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(camera_help(args.camera))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    camera.set(cv2.CAP_PROP_FPS, 30)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return camera


def run(argv=None):
    args = _parse_args(argv)
    camera = None
    writer = None
    try:
        if args.self_test:
            self_test()
            return 0
        import cloak_logs
        cloak_logs.install_crash_hooks()
        if args.download_models:
            import cloak_ml
            cloak_ml.preload_all_models()
            return 0
        if not args.classic:
            import cloak_ui
            return cloak_ui.launch_studio(sys.modules[__name__], args)
        loaded_bg = load_background(args.load_bg) if args.load_bg else None
        camera = _open_camera(args)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, args.width, args.height)

        key_config = PRESETS[args.color]
        latest_frame = None
        notice_text = ""
        notice_until = 0.0

        def on_mouse(event, x, y, _flags, _param):
            nonlocal key_config, notice_text, notice_until
            if latest_frame is None:
                return
            if event == cv2.EVENT_LBUTTONDOWN:
                h, w = latest_frame.shape[:2]
                patch = latest_frame[max(0, y - 4):min(h, y + 5), max(0, x - 4):min(w, x + 5)]
                key_config = key_from_bgr_patch(patch)
                smoother.reset()
                notice_text = f"CALIBRATED  S>={key_config.min_sat}  V>={key_config.min_val}"
                notice_until = time.perf_counter() + 2.5
            elif event == cv2.EVENT_RBUTTONDOWN:
                key_config = PRESETS[args.color]
                smoother.reset()
                notice_text = f"RESET COLOR ({args.color.upper()})"
                notice_until = time.perf_counter() + 2.0

        _attach_mouse(WINDOW, on_mouse)
        capture = BackgroundCapture(args.countdown, args.samples)
        smoother = AlphaSmoother()
        show_mask = False
        first_frame = True
        previous, fps = time.perf_counter(), 0.0
        rec_path = None
        print("Automatic setup: step out with the cloth until READY appears. "
              "Then return and hold it up.")
        print("Click cloth to calibrate | Right-click: reset | B: recapture | M: mask | S: snapshot | R: record | Q/Esc: quit")
        while True:
            ok, original = camera.read()
            if not ok or original is None:
                raise RuntimeError(camera_help(args.camera))
            ratio = min(1.0, 1280 / original.shape[1], 720 / original.shape[0])
            if ratio < 1:
                original = cv2.resize(original, (max(1, round(original.shape[1] * ratio)),
                                                max(1, round(original.shape[0] * ratio))))
            frame = original if args.no_mirror else cv2.flip(original, 1)
            latest_frame = frame
            now = time.perf_counter()
            if first_frame:
                if loaded_bg is not None and loaded_bg.shape == frame.shape:
                    capture.background = loaded_bg
                else:
                    capture.start(now)
                first_frame = False
            if capture.background is not None and capture.background.shape != frame.shape:
                capture.background = None
                capture.start(now)
            if capture.update(frame, now) and args.save_bg:
                save_background(args.save_bg, capture.background)
                notice_text = f"SAVED BG -> {Path(args.save_bg).name}"
                notice_until = now + 2.5

            active_key = _read_trackbars(MASK, key_config) if show_mask else key_config
            alpha = cloth_alpha(
                frame,
                active_key,
                half_res=not args.no_half_res,
                min_area=args.min_area,
                lab_boost=args.shadow_boost,
            )
            if not args.no_smooth:
                alpha = smoother.update(alpha)

            output = frame.copy()
            if capture.background is not None and not capture.active:
                output = composite(frame, capture.background, alpha)
            if writer is not None:
                writer.write(output)

            current = 1 / max(now - previous, 1e-6)
            fps = current if not fps else 0.9 * fps + 0.1 * current
            previous = now
            h, w = frame.shape[:2]
            chip(output, "INVISIBILITY CLOAK", 20, 20)
            chip(output, f"{fps:04.1f} FPS", max(20, w - 145), 20)
            if writer is not None:
                chip(output, f"REC  {rec_path.name}", max(20, w - 260), 66, color=CORAL)
            chip(output, "CLICK CLOTH: CALIBRATE  /  B: BG  /  M: MASK  /  S: SNAP  /  R: REC  /  Q: EXIT",
                 20, h - 48, scale=0.40)
            if capture.active:
                chip(output, capture.message(now), 20, h // 2)
            elif now < notice_until and notice_text:
                chip(output, notice_text, 20, 66)
            else:
                chip(output, f"READY ({active_key.name.upper()}) / HOLD UP CLOTH", 20, 66)

            if show_mask:
                if visible(MASK):
                    cv2.imshow(MASK, (alpha * 255).astype(np.uint8))
                else:
                    show_mask = False
            cv2.imshow(WINDOW, output)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or not visible(WINDOW):
                break
            if key in (ord("b"), ord("B")):
                capture.start(time.perf_counter())
            elif key in (ord("m"), ord("M")):
                show_mask = not show_mask
                if show_mask:
                    cv2.namedWindow(MASK, cv2.WINDOW_NORMAL)
                    _attach_trackbars(MASK, key_config)
                    cv2.imshow(MASK, (alpha * 255).astype(np.uint8))
                elif visible(MASK):
                    cv2.destroyWindow(MASK)
            elif key in (ord("s"), ord("S")):
                snap = Path(f"cloak_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
                if cv2.imwrite(str(snap), output):
                    notice_text = f"SAVED {snap.name}"
                    notice_until = time.perf_counter() + 2.5
            elif key in (ord("r"), ord("R")):
                if writer is None:
                    writer, rec_path = _open_recorder(w, h, fps or 30.0)
                    notice_text = f"RECORDING {rec_path.name}"
                else:
                    writer.release()
                    writer = None
                    notice_text = f"SAVED {rec_path.name}"
                    rec_path = None
                notice_until = time.perf_counter() + 2.5
        return 0
    except KeyboardInterrupt:
        return 0
    except (RuntimeError, ValueError, OSError, cv2.error) as exc:
        print(f"Invisibility cloak: {exc}", file=sys.stderr)
        return 1
    finally:
        if writer is not None:
            writer.release()
        if camera is not None:
            camera.release()
        if args.classic:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(run())
