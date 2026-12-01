"""Thread-safe frame-processing state machine independent of Tkinter widgets."""
from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np

from invisibility_cloak import config as cfg_mod
from invisibility_cloak import core as core_mod
from invisibility_cloak import effects as fx
from invisibility_cloak import logging_utils
from invisibility_cloak import ml
from invisibility_cloak.config import BackgroundMode, DetectionMode, EffectMode
from invisibility_cloak.core import ColorKey, F32Array, U8Array

_LOGGER = logging.getLogger("cloak.ui")

CONFIG_PATH = Path(".cloak_config.json")
DEFAULT_EXPORT_DIR = Path("exports")

DETECTION_MODES = DetectionMode.labels()
BACKGROUND_MODES = BackgroundMode.labels()
EFFECT_MODES = EffectMode.labels()


@dataclass(frozen=True)
class _FrameSettings:
    """Immutable per-frame configuration snapshot taken under lock."""

    detection_mode: DetectionMode
    background_mode: BackgroundMode
    effect_mode: EffectMode
    text_prompt: str
    active_key: ColorKey
    min_area: int
    half_res: bool
    use_smooth: bool
    shadow_boost: bool
    spill_suppression: bool
    exposure_match: bool
    single_cloak: bool
    bg_diff_gate: bool
    skin_guard: bool
    hand_gestures: bool
    show_mask: bool
    depth_cutoff: float
    ghost_opacity: float


class StudioController:
    """Thread-safe frame-processing state machine independent of Tkinter widgets."""

    def __init__(
        self,
        core: Any = core_mod,
        args: Any = None,
        config_path: Path | str = CONFIG_PATH,
        export_dir: Path | str = DEFAULT_EXPORT_DIR,
        log_dir: Path | str | None = None,
    ) -> None:
        self.core = core
        self.config_path = Path(config_path)
        self.export_dir = Path(export_dir)
        self._log_dir = Path(log_dir) if log_dir is not None else None
        self._lock = threading.RLock()
        self._recorder_lock = threading.Lock()

        self.detection_mode: str = DetectionMode.COLOR_RED.label
        self.background_mode: str = BackgroundMode.EMPTY_ROOM.label
        self.effect_mode: str = EffectMode.INVISIBLE.label
        self.text_prompt: str = "blanket"

        self.shadow_boost = bool(getattr(args, "shadow_boost", False))
        self.spill_suppression = True
        self.exposure_match = True
        self.single_cloak = False
        self.bg_diff_gate = False
        self.skin_guard = False
        self.hand_gestures = False
        self.show_mask = False

        self.min_area = int(getattr(args, "min_area", 300))
        self.half_res = not bool(getattr(args, "no_half_res", False))
        self.use_smooth = not bool(getattr(args, "no_smooth", False))
        self.depth_cutoff = 0.55
        self.ghost_opacity = 0.70

        color_name = str(getattr(args, "color", "red"))
        self.detection_mode = DetectionMode.from_color_name(color_name).label
        self.color_key: ColorKey = core.PRESETS.get(color_name, core.DEFAULT_KEY)
        self.min_sat: int = self.color_key.min_sat
        self.min_val: int = self.color_key.min_val

        countdown = float(getattr(args, "countdown", 7.0))
        samples = int(getattr(args, "samples", 20))
        self.capture = core.BackgroundCapture(countdown, samples)
        self.smoother = core.AlphaSmoother()
        self.ml_registry = ml.MLRegistry(log_dir=self._log_dir)
        self.portal: fx.PortalSource | None = None
        self.recorder: fx.PacedVideoRecorder | None = None
        self.rec_path: Path | None = None

        self.notice_text = ""
        self.notice_until = 0.0
        self.shift_warning = ""
        self._phase = 0.0
        self._gesture_ctrl: ml.GestureController | None = None
        self._frame_count = 0
        self._pending_snapshot = False
        self._pending_record_toggle = False
        self._pending_sam_point: tuple[int, int] | None = None

        self._load_saved_config()
        self._apply_cli_overrides(args)

        load_bg_path = getattr(args, "load_bg", None) if args else None
        if load_bg_path:
            self.capture.background = core.load_background(load_bg_path)

    def _report_crash(self, context: str, exc: BaseException) -> None:
        if self._log_dir is not None:
            logging_utils.write_crash_report(context, exc, log_dir=self._log_dir)
        else:
            logging_utils.write_crash_report(context, exc)

    def _load_saved_config(self) -> None:
        cfg = cfg_mod.load_config(self.config_path)
        if not cfg:
            return
        ck = cfg.get("color_key")
        if isinstance(ck, dict):
            try:
                ranges = tuple((int(r[0]), int(r[1])) for r in ck["hue_ranges"])
                self.color_key = self.core.ColorKey(
                    ranges,
                    min_sat=int(ck.get("min_sat", 200)),
                    min_val=int(ck.get("min_val", 25)),
                    name=str(ck.get("name", "custom")),
                    lab_red_boost=bool(ck.get("lab_red_boost", False)),
                )
                self.detection_mode = DetectionMode.from_color_name(self.color_key.name).label
            except (KeyError, TypeError, ValueError, IndexError):
                pass
        self.min_sat = int(cfg.get("min_sat", self.color_key.min_sat))
        self.min_val = int(cfg.get("min_val", self.color_key.min_val))
        for attr in (
            "shadow_boost",
            "spill_suppression",
            "exposure_match",
            "single_cloak",
            "bg_diff_gate",
            "skin_guard",
            "hand_gestures",
        ):
            if attr in cfg:
                setattr(self, attr, bool(cfg[attr]))

        if "detection_mode" in cfg:
            try:
                self.detection_mode = DetectionMode.parse(str(cfg["detection_mode"])).label
            except ValueError:
                pass
        if "background_mode" in cfg:
            try:
                bg_enum = BackgroundMode.parse(str(cfg["background_mode"]))
                if bg_enum != BackgroundMode.CUSTOM_PORTAL:
                    self.background_mode = bg_enum.label
            except ValueError:
                pass
        if "effect_mode" in cfg:
            try:
                self.effect_mode = EffectMode.parse(str(cfg["effect_mode"])).label
            except ValueError:
                pass
        if "text_prompt" in cfg and str(cfg["text_prompt"]).strip():
            self.text_prompt = str(cfg["text_prompt"]).strip()
        if "depth_cutoff" in cfg:
            self.depth_cutoff = float(np.clip(float(cfg["depth_cutoff"]), 0.05, 1.0))
        if "ghost_opacity" in cfg:
            self.ghost_opacity = float(np.clip(float(cfg["ghost_opacity"]), 0.05, 1.0))

    def _apply_cli_overrides(self, args: Any) -> None:
        if args is None:
            return
        explicit = set(getattr(args, "explicit_flags", ()))
        if "color" in explicit:
            color_name = str(getattr(args, "color", "red"))
            self.color_key = self.core.PRESETS.get(color_name, self.core.DEFAULT_KEY)
            self.min_sat = self.color_key.min_sat
            self.min_val = self.color_key.min_val
            self.detection_mode = DetectionMode.from_color_name(color_name).label
        if "shadow_boost" in explicit:
            self.shadow_boost = bool(getattr(args, "shadow_boost", False))
        if "min_area" in explicit:
            self.min_area = int(getattr(args, "min_area", 300))
        if "no_half_res" in explicit:
            self.half_res = not bool(getattr(args, "no_half_res", False))
        if "no_smooth" in explicit:
            self.use_smooth = not bool(getattr(args, "no_smooth", False))

    def save_current_config(self) -> None:
        with self._lock:
            det_enum = DetectionMode.parse(self.detection_mode)
            bg_enum = BackgroundMode.parse(self.background_mode)
            eff_enum = EffectMode.parse(self.effect_mode)
            cfg_mod.save_config(
                self.config_path,
                {
                    "color_key": self.color_key.with_thresholds(self.min_sat, self.min_val),
                    "min_sat": self.min_sat,
                    "min_val": self.min_val,
                    "shadow_boost": self.shadow_boost,
                    "spill_suppression": self.spill_suppression,
                    "exposure_match": self.exposure_match,
                    "single_cloak": self.single_cloak,
                    "bg_diff_gate": self.bg_diff_gate,
                    "skin_guard": self.skin_guard,
                    "hand_gestures": self.hand_gestures,
                    "detection_mode": det_enum.value,
                    "background_mode": bg_enum.value,
                    "effect_mode": eff_enum.value,
                    "text_prompt": self.text_prompt,
                    "depth_cutoff": self.depth_cutoff,
                    "ghost_opacity": self.ghost_opacity,
                },
            )
            self.set_notice("SAVED CONFIG", 2.5)

    def set_notice(self, text: str, duration: float = 2.5, now: float | None = None) -> None:
        t = time.perf_counter() if now is None else float(now)
        with self._lock:
            self.notice_text = text
            self.notice_until = t + duration

    def set_detection_mode(self, mode: DetectionMode | str) -> None:
        parsed = DetectionMode.parse(mode)
        with self._lock:
            self.detection_mode = parsed.label
            preset_name = parsed.preset_name
            if preset_name is not None:
                self.color_key = self.core.PRESETS[preset_name]
                self.min_sat, self.min_val = self.color_key.min_sat, self.color_key.min_val
            self.smoother.reset()
        _LOGGER.info("Detection mode -> %s", parsed.label)
        for key in ("sam2", "yoloworld", "person", "clothes", "depth"):
            self.ml_registry.clear_error(key)

    def set_background_mode(self, mode: BackgroundMode | str) -> None:
        parsed = BackgroundMode.parse(mode)
        with self._lock:
            self.background_mode = parsed.label

    def set_effect_mode(self, mode: EffectMode | str) -> None:
        parsed = EffectMode.parse(mode)
        with self._lock:
            self.effect_mode = parsed.label

    def set_toggle(self, attr: str, value: bool) -> None:
        with self._lock:
            if hasattr(self, attr):
                setattr(self, attr, bool(value))

    def set_threshold(self, attr: str, value: int) -> None:
        with self._lock:
            if attr in ("min_sat", "min_val"):
                setattr(self, attr, max(0, min(255, int(value))))

    def set_text_prompt(self, prompt: str) -> None:
        cleaned = (prompt or "").strip() or "blanket"
        with self._lock:
            self.text_prompt = cleaned
            self.set_notice(f"PROMPT: {cleaned}", 2.0)

    def set_depth_cutoff(self, value: float) -> None:
        with self._lock:
            self.depth_cutoff = float(np.clip(float(value), 0.05, 1.0))

    def set_ghost_opacity(self, value: float) -> None:
        with self._lock:
            self.ghost_opacity = float(np.clip(float(value), 0.05, 1.0))

    def get_status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            recording = self.recorder is not None
            rec_name = self.rec_path.name if self.rec_path is not None else ""
            return {
                "detection_mode": self.detection_mode,
                "background_mode": self.background_mode,
                "effect_mode": self.effect_mode,
                "shift_warning": self.shift_warning,
                "recording": recording,
                "rec_name": rec_name,
                "capture_active": self.capture.active,
                "notice_text": self.notice_text,
                "notice_until": self.notice_until,
                "show_mask": self.show_mask,
                "ml_status": self.ml_registry.status_text,
                "device_label": self.ml_registry.device_label,
            }

    def set_portal_path(self, path: Path | str) -> None:
        new_portal = fx.PortalSource(path)
        with self._lock:
            if self.portal is not None:
                self.portal.release()
            self.portal = new_portal
            self.background_mode = BackgroundMode.CUSTOM_PORTAL.label
            self.set_notice(f"PORTAL: {Path(path).name}", 2.5)

    def handle_click(self, frame: U8Array | None, x: int, y: int, now: float | None = None) -> None:
        if frame is None:
            return
        t = time.perf_counter() if now is None else float(now)
        h, w = frame.shape[:2]
        cx = max(0, min(w - 1, int(x)))
        cy = max(0, min(h - 1, int(y)))
        with self._lock:
            det_enum = DetectionMode.parse(self.detection_mode)
            if det_enum == DetectionMode.ML_SAM2:
                self._pending_sam_point = (cx, cy)
                _LOGGER.info("SAM 2 click point queued at (%d, %d)", cx, cy)
                self.set_notice(f"SAM POINT ({cx}, {cy})", 2.0, t)
                return

            patch = frame[max(0, cy - 4) : min(h, cy + 5), max(0, cx - 4) : min(w, cx + 5)]
            self.color_key = self.core.key_from_bgr_patch(patch)
            self.min_sat = self.color_key.min_sat
            self.min_val = self.color_key.min_val
            if det_enum.is_color:
                self.detection_mode = DetectionMode.COLOR_CUSTOM.label
            self.smoother.reset()
            self.set_notice(f"CALIBRATED S>={self.min_sat} V>={self.min_val}", 2.5, t)

    def reset_color(self) -> None:
        with self._lock:
            self.color_key = self.core.PRESETS["red"]
            self.min_sat = self.color_key.min_sat
            self.min_val = self.color_key.min_val
            self.detection_mode = DetectionMode.COLOR_RED.label
            self.smoother.reset()
            self.set_notice("RESET COLOR (RED)", 2.0)

    def start_recapture(self, now: float | None = None) -> None:
        t = time.perf_counter() if now is None else float(now)
        with self._lock:
            self.capture.start(t)

    def skip_countdown(self, frame: U8Array | None) -> None:
        if frame is None:
            return
        with self._lock:
            self.capture.background = frame.copy()
            self.capture.deadline = None
            self.capture.frames.clear()
            self.set_notice("BACKGROUND CAPTURED", 2.0)

    def save_snapshot(self, frame: U8Array | None, now: float | None = None) -> Path | None:
        """Write a PNG snapshot to ``exports/`` and update notice text; returns saved Path."""
        if frame is None:
            return None
        t = time.perf_counter() if now is None else float(now)
        snap: Path = self.core.make_export_path("cloak", "png", export_dir=self.export_dir)
        if cv2.imwrite(str(snap), frame):
            self.set_notice(f"SAVED {snap.name}", 2.5, t)
            return snap
        return None

    def toggle_recording(self, width: int, height: int, now: float | None = None) -> bool:
        t = time.perf_counter() if now is None else float(now)
        with self._recorder_lock, self._lock:
            if self.recorder is None:
                path: Path = self.core.make_export_path("cloak", "mp4", export_dir=self.export_dir)
                self.recorder = fx.PacedVideoRecorder(path, width, height, fps=30.0)
                self.rec_path = path
                self.set_notice(f"RECORDING {path.name}", 2.5, t)
                return True
            self.recorder.release()
            name = self.rec_path.name if self.rec_path else "video.mp4"
            self.recorder = None
            self.rec_path = None
            self.set_notice(f"SAVED {name}", 2.5, t)
            return False

    def consume_pending_actions(
        self,
        output: U8Array,
        frame_shape: tuple[int, ...],
        now: float | None = None,
    ) -> None:
        """Execute gesture-triggered snapshot or recording toggle."""
        with self._lock:
            snap = self._pending_snapshot
            rec = self._pending_record_toggle
            self._pending_snapshot = False
            self._pending_record_toggle = False
        if snap:
            self.save_snapshot(output, now=now)
        if rec:
            self.toggle_recording(frame_shape[1], frame_shape[0], now=now)

    def _snapshot_settings(self) -> _FrameSettings:
        return _FrameSettings(
            detection_mode=DetectionMode.parse(self.detection_mode),
            background_mode=BackgroundMode.parse(self.background_mode),
            effect_mode=EffectMode.parse(self.effect_mode),
            text_prompt=self.text_prompt,
            active_key=self.color_key.with_thresholds(self.min_sat, self.min_val),
            min_area=self.min_area,
            half_res=self.half_res,
            use_smooth=self.use_smooth,
            shadow_boost=self.shadow_boost,
            spill_suppression=self.spill_suppression,
            exposure_match=self.exposure_match,
            single_cloak=self.single_cloak,
            bg_diff_gate=self.bg_diff_gate,
            skin_guard=self.skin_guard,
            hand_gestures=self.hand_gestures,
            show_mask=self.show_mask,
            depth_cutoff=self.depth_cutoff,
            ghost_opacity=self.ghost_opacity,
        )

    def _compute_alpha(self, frame: U8Array, settings: _FrameSettings, now: float) -> F32Array:
        mode = settings.detection_mode
        if mode.is_color or mode == DetectionMode.ML_DEPTH_COLOR:
            alpha: F32Array = self.core.cloth_alpha(
                frame,
                settings.active_key,
                half_res=settings.half_res,
                min_area=settings.min_area,
                lab_boost=settings.shadow_boost,
            )
            if mode != DetectionMode.ML_DEPTH_COLOR:
                return alpha
            depth = self.ml_registry.get_or_load(
                "depth", lambda d: ml.DepthGatedDetector(d), "Depth Anything V2"
            )
            if depth is None:
                return alpha
            return np.asarray(
                depth.gate_alpha(frame, alpha, settings.depth_cutoff),
                dtype=np.float32,
            )

        if mode == DetectionMode.ML_SAM2:
            seg = self.ml_registry.get_or_load("sam2", lambda d: ml.SAMClickSegmenter(d), "SAM 2")
            if seg is None:
                return np.zeros(frame.shape[:2], dtype=np.float32)
            with self._lock:
                pending_pt = self._pending_sam_point
                self._pending_sam_point = None
            if pending_pt is not None:
                px, py = pending_pt
                seg.set_point(px, py)
                _LOGGER.info("Applied SAM 2 point (%d, %d)", px, py)
                self.set_notice(f"SAM POINT ({px}, {py})", 2.0, now)
            out: F32Array | None = seg.segment(frame)
            return np.zeros(frame.shape[:2], dtype=np.float32) if out is None else out

        if mode == DetectionMode.ML_YOLOWORLD:
            seg = self.ml_registry.get_or_load(
                "yoloworld", lambda d: ml.TextPromptSegmenter(d), "YOLO-World"
            )
            if seg is None:
                return np.zeros(frame.shape[:2], dtype=np.float32)
            seg.set_prompt(settings.text_prompt)
            return np.asarray(seg.segment(frame), dtype=np.float32)

        if mode == DetectionMode.ML_PERSON:
            seg = self.ml_registry.get_or_load(
                "person", lambda _d: ml.PersonSegmenter(), "MediaPipe Person"
            )
            if seg is None:
                return np.zeros(frame.shape[:2], dtype=np.float32)
            return np.asarray(seg.segment(frame), dtype=np.float32)

        if mode == DetectionMode.ML_CLOTHES:
            seg = self.ml_registry.get_or_load(
                "clothes", lambda d: ml.ClothingSegmenter(d), "SegFormer Clothes"
            )
            if seg is None:
                return np.zeros(frame.shape[:2], dtype=np.float32)
            return np.asarray(seg.segment(frame), dtype=np.float32)

        return np.zeros(frame.shape[:2], dtype=np.float32)

    def _resolve_background(
        self,
        frame: U8Array,
        alpha: F32Array,
        settings: _FrameSettings,
        now: float,
    ) -> tuple[U8Array | None, bool]:
        bg_mode = settings.background_mode
        if bg_mode == BackgroundMode.CUSTOM_PORTAL:
            with self._lock:
                portal = self.portal
                if portal is not None:
                    h, w = frame.shape[:2]
                    return portal.read_frame(w, h), True

        if bg_mode == BackgroundMode.AI_INPAINT:
            lama = self.ml_registry.get_or_load(
                "lama", lambda d: ml.LamaInpainter(d), "LaMa Inpaint"
            )
            return (None, False) if lama is None else (lama.inpaint(frame, alpha), False)

        with self._lock:
            if self.capture.background is not None and self.capture.background.shape != frame.shape:
                self.capture.background = None
                self.capture.start(now)
            self.capture.update(frame, now)
            if self.capture.background is not None and not self.capture.active:
                return self.capture.background, False
        return None, False

    def _process_gestures(self, frame: U8Array, settings: _FrameSettings, now: float) -> None:
        if not settings.hand_gestures:
            return
        ctrl = self.ml_registry.get_or_load(
            "gestures", lambda _d: ml.GestureController(), "Hand Gestures"
        )
        if ctrl is None:
            return
        self._gesture_ctrl = ctrl
        try:
            action = ctrl.process(frame, now)
            if action == "recapture":
                self.start_recapture(now)
                self.set_notice("GESTURE: RECAPTURE BG", 2.0, now)
            elif action == "snapshot":
                self.set_notice("GESTURE: SNAPSHOT", 2.0, now)
                with self._lock:
                    self._pending_snapshot = True
            elif action == "record":
                with self._lock:
                    self._pending_record_toggle = True
        except Exception as exc:
            with self._lock:
                self.hand_gestures = False
            self.set_notice(f"GESTURE ERR: {exc}", 3.0, now)

    def process_frame(self, frame: U8Array, now: float | None = None) -> tuple[U8Array, F32Array]:
        """Process one camera frame without holding ``self._lock`` across heavy vision/ML work."""
        t = time.perf_counter() if now is None else float(now)
        with self._lock:
            self._frame_count += 1
            self._phase += 0.35
            frame_idx = self._frame_count
            phase = self._phase
            settings = self._snapshot_settings()
            skip_detection = self.capture.active and not settings.show_mask

        self._process_gestures(frame, settings, t)

        if skip_detection:
            alpha = np.zeros(frame.shape[:2], dtype=np.float32)
        else:
            try:
                alpha = self._compute_alpha(frame, settings, t)
            except Exception as exc:
                self._report_crash(f"Detection ({settings.detection_mode.label})", exc)
                self.set_notice(f"DETECTION ERR: {exc}", 3.0, t)
                alpha = np.zeros(frame.shape[:2], dtype=np.float32)

        if settings.skin_guard:
            alpha = fx.apply_skin_guard(alpha, frame)

        try:
            bg, is_portal = self._resolve_background(frame, alpha, settings, t)
        except Exception as exc:
            self._report_crash(f"Background ({settings.background_mode.label})", exc)
            self.set_notice(f"BG ERR: {exc}", 3.0, t)
            bg, is_portal = None, False

        is_empty_room = settings.background_mode == BackgroundMode.EMPTY_ROOM
        if not skip_detection:
            if bg is not None and not is_portal and settings.bg_diff_gate and is_empty_room:
                alpha = fx.bg_diff_gate(frame, bg, alpha)
            if settings.single_cloak:
                alpha = fx.largest_component_mask(alpha, min_area=max(1, settings.min_area))
            if settings.use_smooth:
                alpha = self.smoother.update(alpha)

        shift_warn = ""
        if bg is not None:
            if not is_portal and (frame_idx % 15) == 0 and is_empty_room:
                _, _, mag = fx.estimate_camera_shift(frame, bg, alpha)
                if mag > 4.0:
                    shift_warn = f"Camera shifted ({mag:.1f}px) - press Capture BG"
            if not is_portal and settings.exposure_match:
                bg_matched = fx.match_exposure(frame, bg, alpha)
                if bg_matched is not None:
                    bg = bg_matched
            fg = (
                fx.suppress_spill(frame, alpha, key=settings.active_key)
                if settings.spill_suppression
                else frame
            )
            output = fx.apply_effect(
                fg,
                bg,
                alpha,
                settings.effect_mode,
                opacity=settings.ghost_opacity,
                phase=phase,
            )
        else:
            output = frame.copy()

        with self._lock:
            self.shift_warning = shift_warn

        with self._recorder_lock:
            if self.recorder is not None:
                self.recorder.write(output, t)

        return output, alpha

    def close(self) -> None:
        with self._recorder_lock:
            if self.recorder is not None:
                self.recorder.release()
                self.recorder = None
                self.rec_path = None
        with self._lock:
            if self.portal is not None:
                self.portal.release()
                self.portal = None
        self.ml_registry.close_all()
